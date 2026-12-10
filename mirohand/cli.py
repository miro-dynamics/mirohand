"""Command-line interfaces for clip and video inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .bundle import DEFAULT_BUNDLE
from .predictor import MiroHandInference


def clip_main():
    parser = argparse.ArgumentParser(description='MiroHand T8 inference from RGB, optional K, and aligned sensor depth.')
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--backbone', type=Path)
    parser.add_argument('--mano-root', type=Path)
    parser.add_argument('--input', type=Path, required=True, help='NPZ with rgb and optional camera/depth fields')
    parser.add_argument('--prepared', action='store_true', help='NPZ already contains the T8 model input dictionary')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--mode', choices=('auto', 'full', 'rgb', 'rgb_k', 'rgb_k_depth'), default='full')
    parser.add_argument('--presence-threshold', type=float)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--heatmaps', action='store_true')
    args = parser.parse_args()
    if args.threads < 1:
        raise ValueError('--threads must be positive')
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    engine = MiroHandInference(args.bundle, args.checkpoint, device=args.device, backbone=args.backbone, mano_root=args.mano_root)
    with np.load(args.input, allow_pickle=False) as data:
        if args.prepared:
            result, provenance = engine.predict_prepared(data, mode=args.mode,
                include_heatmaps=args.heatmaps, presence_threshold=args.presence_threshold)
        else:
            result, provenance = engine.predict_clip(data['rgb'], data['K'] if 'K' in data else None,
                **{k: data[k] for k in ('depth_mm', 'depth_m', 'distortion', 'max_angle') if k in data},
                camera_model=str(data['camera_model'].item()) if 'camera_model' in data else 'pinhole',
                mode=args.mode, include_heatmaps=args.heatmaps, presence_threshold=args.presence_threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    args.output.with_suffix('.json').write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(dict(status='PASS', output=str(args.output), **provenance), ensure_ascii=False))


def video_main():
    import cv2

    p = argparse.ArgumentParser(description='Run offline T8 inference over an RGB video, with bounded decoding memory.')
    p.add_argument('--video', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--camera-json', type=Path)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--backbone', type=Path)
    p.add_argument('--mano-root', type=Path)
    p.add_argument('--max-frames', type=int, help='Read at most this many frames')
    p.add_argument('--presence-threshold', type=float)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError('Choose a new output path')
    if args.threads < 1:
        raise ValueError('--threads must be positive')
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
    if args.max_frames is not None and args.max_frames < 1:
        p.error('--max-frames must be positive')
    K = distortion = max_angle = None
    camera_model = 'pinhole'
    if args.camera_json:
        camera = json.loads(args.camera_json.read_text())
        K = np.asarray(camera['K'], np.float32)
        distortion = camera.get('distortion')
        camera_model = camera.get('camera_model', 'pinhole')
        max_angle = camera.get('max_angle')
    engine = MiroHandInference(checkpoint=args.checkpoint, device=args.device, backbone=args.backbone, mano_root=args.mano_root)
    from .video import predict_video

    result, provenance = predict_video(
        engine, args.video, K=K, distortion=distortion, camera_model=camera_model,
        max_angle=max_angle, max_frames=args.max_frames,
        presence_threshold=args.presence_threshold,
    )
    decoded = provenance["frames"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    args.output.with_suffix('.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(dict(status='complete', frames=decoded, output=str(args.output))))
