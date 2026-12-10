"""python -m postprocessing: cached or end-to-end MiroHand refinement."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

from .api import optimize
from .common import nz,save,entropy_confidence

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['cached','infer'])
    inputs=p.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--input',type=Path,help='NPZ, see README')
    inputs.add_argument('--video',type=Path,help='Video, infer only; requires --calibration')
    p.add_argument('--output',type=Path,required=True,help='New output directory')
    p.add_argument('--mano-root',type=Path,required=True)
    p.add_argument('--mode',choices=['rgb','rgb_k','rgb_k_depth'],default='rgb_k')
    p.add_argument('--stride',type=int,default=8,
                   help='Base T8 window stride (infer only)')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--evidence',type=Path,help='Own confidence NPZ (cached only)')
    p.add_argument('--depth',type=Path,help='NPZ containing depth_m (cached only)')
    p.add_argument('--bundle',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--backbone',type=Path,help='Optional shared base-model backbone directory')
    p.add_argument('--expected-sha256',help='Required for infer; actual checkpoint identity')
    p.add_argument('--threshold',type=float,default=.5)
    p.add_argument('--calibration',type=Path,help='Pinhole or native fisheye calibration JSON')
    p.add_argument('--snapshots',action='store_true')
    a=p.parse_args(argv)
    if not 1 <= a.stride <= 8:
        p.error('--stride must be between 1 and 8')
    if a.command=='cached' and a.stride!=8:
        p.error('--stride values other than 8 require infer')
    if a.command=='infer' and (not a.bundle or not a.checkpoint or not a.expected_sha256):
        p.error('infer requires --bundle, --checkpoint and --expected-sha256 (no silent default weight)')
    if a.command=='cached' and a.calibration:
        p.error('cached expects already camera-mapped raw')
    if a.video and (a.command!='infer' or not a.calibration):
        p.error('--video requires infer and --calibration')
    if a.command=='infer' and (a.depth or a.evidence):
        p.error('infer extracts own evidence; include registered depth_m in input NPZ')
    cal=json.loads(a.calibration.read_text()) if a.calibration else None
    a.output.mkdir(parents=True,exist_ok=False)
    if a.video:
        from .inference import load_video
        data=load_video(a.video,cal)
    else:
        data=nz(a.input)
        if a.command=='infer':
            if 'rgb' not in data and 'video' in data:
                data['rgb']=data['video']
            if 'depth_m' not in data and 'depth_mm' in data and a.mode=='rgb_k_depth':
                depth_mm=data['depth_mm']
                if depth_mm.dtype!=np.uint16:
                    p.error('depth_mm must contain uint16 millimeters')
                data['depth_m']=depth_mm.astype(np.float32)*0.001
            if 'image_model' in data:
                model=str(data['image_model'])
                if model!=(cal or {}).get('image_model','pinhole_rectified'):
                    p.error('Input image_model must match the supplied calibration')
    receipts=[]
    if a.command=='infer':
        bundle_dir=str(a.bundle.resolve())
        if bundle_dir not in sys.path:
            sys.path.insert(0,bundle_dir)
        from mirohand import MiroHandInference
        from .inference import predict_sequence
        engine=MiroHandInference(bundle=a.bundle,checkpoint=a.checkpoint,backbone=a.backbone,mano_root=a.mano_root,device=a.device)
        distortion=data.get('distortion')
        if cal and cal.get('image_model') in ('pinhole_rectified','pinhole'):
            if tuple(cal['image_size_hw'])!=tuple(data['rgb'].shape[1:3]):
                raise ValueError('Source dimensions do not match calibration')
            data['K']=np.asarray(cal['K'])
            if 'distortion' in cal:
                distortion=np.asarray(cal['distortion'],dtype=np.float64)
            cal=None
        depth=data.get('depth_m')
        raw,confidence,receipts=predict_sequence(engine,data['rgb'],None if cal else data['K'],
            frame_ids=data['frame_ids'],timestamps_s=data['timestamps_s'],mode=a.mode,
            threshold=a.threshold,depth_m=depth,calibration=cal,expected_sha256=a.expected_sha256,
            stride=a.stride,distortion=distortion)
        del engine
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        save(a.output/'raw.npz',raw)
        save(a.output/'evidence.npz',dict(keypoint_confidence=confidence,frame_ids=raw['frame_ids']))
    else:
        raw=data
        ev=nz(a.evidence) if a.evidence else data
        if 'frame_ids' in ev:np.testing.assert_array_equal(ev['frame_ids'],raw['frame_ids'])
        if 'raw_sha256' in ev and str(ev['raw_sha256'])!=hashlib.sha256(a.input.read_bytes()).hexdigest():
            raise ValueError('Own-point evidence was extracted from another raw cache')
        if 'checkpoint_sha256' in ev and 'source' in raw and str(ev['checkpoint_sha256'])!=str(raw['source']):
            raise ValueError('Own-point evidence belongs to another checkpoint')
        confidence=ev.get('keypoint_confidence')
        if confidence is None:confidence=entropy_confidence(ev['heatmap_logits'])
        depth=nz(a.depth)['depth_m'] if a.depth else data.get('depth_m')
    def snapshot(name,state):
        if a.snapshots:
            save(a.output/(name+'_state.npz'),{k:state[k] for k in ('rotation','beta','wrist','valid','frame_ids','timestamps_s')})
    state,report=optimize(raw,confidence,mano_dir=a.mano_root,
        mode=a.mode,depth_m=depth,snapshot=snapshot)
    save(a.output/'optimized.npz',state)
    report.update(mode=a.mode,stride=a.stride,
                  base_receipts=receipts,checkpoint_sha256=str(raw.get('source','UNKNOWN')),
                  frames=len(raw['wrist']))
    (a.output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(a.output/'optimized.npz')

if __name__=='__main__':main()
