"""Connect MiroHand clip predictions to sequence refinement."""
from collections import defaultdict
import numpy as np

from .api import optimize
from .common import entropy_confidence
from .refiner import predict_sequence_overlap
from . import camera


def load_video(path,calibration):
    """Decode all frames; explicit timestamps override the declared CFR rate."""
    import cv2
    cap=cv2.VideoCapture(str(path));frames=[]
    if not cap.isOpened():raise ValueError('Cannot open input video')
    fps=float(cap.get(cv2.CAP_PROP_FPS))
    try:
        while True:
            ok,bgr=cap.read()
            if not ok:break
            frames.append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:raise ValueError('No decodable frames')
    rgb=np.stack(frames);n=len(rgb)
    if tuple(calibration['image_size_hw'])!=tuple(rgb.shape[1:3]):
        raise ValueError('Video size does not match calibration')
    if 'timestamps_s' in calibration:
        ts=np.asarray(calibration['timestamps_s'])
    else:
        fps=float(calibration.get('fps',fps))
        if not np.isfinite(fps) or fps<=0:raise ValueError('Supply timestamps_s or valid CFR fps')
        ts=np.arange(n)/fps
    model=calibration.get('image_model')
    if model not in ('pinhole_rectified','pinhole','fisheye624_native'):
        raise ValueError('Declare image_model as pinhole_rectified, pinhole or fisheye624_native')
    data = dict(rgb=rgb,K=np.asarray(calibration['K']),timestamps_s=ts,
                frame_ids=np.asarray(calibration.get('frame_ids',np.arange(n))))
    if model != 'fisheye624_native' and 'distortion' in calibration:
        data['distortion'] = np.asarray(calibration['distortion'], dtype=np.float64)
    return data


def predict_sequence(engine, rgb, K, *, frame_ids, timestamps_s, mode='rgb_k',
                     threshold=0.5, depth_m=None, calibration=None,
                     expected_sha256=None, stride=8, distortion=None):
    """T8 forward with tails retained; optimization later uses the WHOLE input.

    K is source-image pinhole K, with optional Brown distortion. Strides below
    8 fuse overlapping windows. For native fisheye use calibration
    (CAMERAS.md) and omit K. Raw predictions are in optimization_camera.
    Pass a mirohand.MiroHandInference instance as engine. Receipts record the
    checkpoint and presence threshold.
    """
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3 or len(rgb)<1:
        raise ValueError('rgb must be nonempty RGB uint8 [T,H,W,3]')
    n = len(rgb)
    ids, ts = np.asarray(frame_ids), np.asarray(timestamps_s)
    if ids.shape != (n,) or ts.shape != (n,) or not np.isfinite(ts).all() or not np.isfinite(ids).all() or not np.all(np.diff(ts)>0) or not np.all(np.diff(ids)>0):
        raise ValueError('Supply finite, increasing frame IDs and timestamps for every frame')
    if mode not in ('rgb','rgb_k','rgb_k_depth') or not 0<=threshold<=1:
        raise ValueError('Invalid mode or presence threshold')
    if not isinstance(stride, (int, np.integer)) or isinstance(stride, bool) or not 1 <= int(stride) <= 8:
        raise ValueError('stride must be an integer in [1, 8]')
    stride = int(stride)
    fisheye = calibration is not None
    if fisheye and distortion is not None:
        raise ValueError('Pass fisheye distortion inside calibration, not distortion=')
    if mode=='rgb_k_depth':
        if depth_m is None or np.shape(depth_m)!=rgb.shape[:3] or not np.issubdtype(np.asarray(depth_m).dtype,np.floating):
            raise ValueError('Depth must be floating registered camera-Z meters [T,H,W]')
    elif depth_m is not None:
        raise ValueError('Sensor depth is only allowed in rgb_k_depth')
    geom = None
    if fisheye:
        if K is not None:
            raise ValueError('Use calibration, not a second ambiguous K, for native fisheye')
        geom = camera.validate_fisheye(calibration,n,rgb.shape[1:3],mode)
        target_K = geom['optimization_K']
        image_hw = geom['optimization_hw']
    else:
        if K is None:
            raise ValueError('Explicit source-image geometry K is required even in RGB mode')
        target_K = camera.expand(K,n,(3,3),'K',dtype=None)
        camera.pinhole_K(target_K)
        image_hw = rgb.shape[1:3]
    if stride != 8:
        raw, confidence, receipts, _ = predict_sequence_overlap(
            engine, rgb, None if fisheye else target_K,
            frame_ids=ids, timestamps_s=ts,
            stride=stride, mode=mode, threshold=threshold, distortion=distortion,
            depth_m=depth_m, calibration=calibration, expected_sha256=expected_sha256,
        )
        return raw, confidence, receipts

    values, receipts, confidence = defaultdict(list), [], []
    for lo in range(0,n,8):
        hi=min(lo+8,n); sl=slice(lo,hi); count=hi-lo
        if fisheye:
            from mirohand.preprocessing import prepare_clip
            frames=np.rot90(rgb[sl],-int(geom['image_rotation_cw'])//90,axes=(1,2)).copy()
            arrays,pre=prepare_clip(engine.bundle,frames,K=geom['model_K'][sl],
                distortion=geom['distortion'][sl],max_angle=geom['max_angle'][sl],
                camera_model='fisheye624',mode=mode)
            result,receipt=engine.predict_prepared(arrays,mode=mode,include_heatmaps=True,presence_threshold=threshold)
            receipt=dict(receipt,preprocessing=pre)
            mapped=camera.remap_prediction(None,result,arrays,dict(R_from_native=geom['R_from_native'][sl]),target_K[sl])
            bad,repaired,accepted=camera.geometry_status(mapped,result,receipt)
            if np.any(result['display_keep'][:count]&bad):
                raise ValueError('Unsafe native ray/range in claimed hand; no silent rejection or focal fallback')
            receipt['verified_range_repairs']=int((result['display_keep'][:count]&accepted).sum())
        else:
            kw={} if depth_m is None else dict(depth_m=depth_m[sl])
            if distortion is not None:
                kw['distortion'] = distortion
            result,receipt=engine.predict_clip(rgb[sl],K=target_K[sl],mode=mode,
                include_heatmaps=True,presence_threshold=threshold,**kw)
            names=dict(rotation='mano_rotation_matrices',beta='mano_shape',wrist='wrist_root_translation',
                       joints='joints_camera',direct_uv_canvas='direct_uv_px')
            mapped={k:np.asarray(result[v])[:count] for k,v in names.items()}
            aff = np.asarray(receipt['preprocessing']['input_rectified_to_canvas'], dtype=np.float32)
            if aff.ndim == 3:
                aff = aff[0] if len(aff) == 1 else aff[:count]
            mapped['raster_affine'] = camera.expand(aff, count, (3, 3), 'input_rectified_to_canvas')
        if expected_sha256 is not None and receipt['checkpoint_sha256']!=expected_sha256:
            raise ValueError('Actual checkpoint SHA256 differs from requested checkpoint')
        keep=np.asarray(result['display_keep'][:count],bool)
        score=np.asarray(result['presence_score'][:count])
        output_valid=np.asarray(result['presence_output_valid'][:count],bool)
        np.testing.assert_array_equal(keep,(score>=threshold)&output_valid)
        for k,v in dict(**mapped,valid=keep,score=score,presence_output_valid=output_valid).items():
            values[k].append(v)
        for k in ('mcp_range_m','mcp_range_valid'):
            if k in result:values[k].append(result[k][:count])
        confidence.append(entropy_confidence(result['heatmap_logits'][:count]))
        receipts.append(receipt)
    if len({r['checkpoint_sha256'] for r in receipts})!=1:
        raise ValueError('Checkpoint changed within sequence')
    raw={k:np.concatenate(v) for k,v in values.items()}
    raw.update(K=target_K,image_hw=np.array(image_hw),frame_ids=ids,
               timestamps_s=ts,output_frame=np.array('optimization_camera'),
               source=np.array(receipts[0]['checkpoint_sha256']),mode=np.array(mode))
    return raw, np.concatenate(confidence), receipts


def predict_and_optimize(engine, rgb, K, *, mano_dir, snapshot=None, config=None,
                         stride=8, distortion=None, depth_confidence=None, **kwargs):
    """Predict and refine an RGB sequence with a loaded engine.

    Keeps the caller-owned engine on its original device. For smaller GPUs use
    predict_sequence, release the engine, then optimize (as the CLI does).
    """
    raw,confidence,receipts=predict_sequence(engine,rgb,K,stride=stride,distortion=distortion,**kwargs)
    state,report=optimize(raw,confidence,mano_dir=mano_dir,
        mode=kwargs.get('mode','rgb_k'),depth_m=kwargs.get('depth_m'),
        depth_confidence=depth_confidence,snapshot=snapshot,config=config)
    return state,dict(report,base_receipts=receipts)
