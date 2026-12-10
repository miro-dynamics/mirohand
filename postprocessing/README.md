# MiroHand Post-processing

Refine MANO with MiroHand's 2D keypoints, per-joint heatmap confidence, and optional registered depth. [中文](README.zh-CN.md)

## Setup

Run from the repository root in the base-model environment.

```bash
python -m pip install -r postprocessing/requirements.txt
python -m postprocessing.tests
```

Install the pinned dependencies with `python download_weights.py`. Supply licensed
`MANO_LEFT.pkl` and `MANO_RIGHT.pkl` in one directory. See [third-party components](THIRD_PARTY.md).
## Existing MiroHand output

```python
from postprocessing import optimize, entropy_confidence

confidence = entropy_confidence(heatmap_logits)  # [T,2,21,N] or [...,H,W] -> [T,2,21]
result, report = optimize(raw, confidence, mano_dir="assets/mano", mode="rgb_k")
```

`raw` is an array dictionary. Units are meters; hand order is `[left, right]`.

| Field | Shape / meaning |
|---|---|
| `rotation`, `beta`, `wrist` | `[T,2,16,3,3]`, `[T,2,10]`, `[T,2,3]` MANO state |
| `joints`, `valid`, `score` | `[T,2,21,3]`, boolean `[T,2]`, probability `[T,2]` |
| `direct_uv_canvas` | `[T,2,21,2]`, direct head output, not projected 3D joints |
| `raster_affine` | `[T,3,3]`, source pixels → model canvas pixels |
| `K`, `image_hw` | `[T,3,3]` source pinhole calibration, `[height,width]` |
| `frame_ids`, `timestamps_s` | `[T]`, strictly increasing source IDs and seconds |

Use finite raw MANO states even for undetected slots; never shrink the sequence.
Returned `rotation/beta/wrist/valid` are authoritative. `joints_camera_m` and
`vertices_camera_m` are recomputed from the final state in `optimization_camera`.
The decoder uses universal MANO tips; dataset-specific scoring tips belong to the evaluator.

```bash
python -m postprocessing cached --input raw.npz --evidence own_points.npz \
  --mano-root assets/mano --mode rgb_k --output refined
```

`own_points.npz` contains `keypoint_confidence` (and preferably `frame_ids`), or
`heatmap_logits`.

## Base model → refinement

Input NPZ: `rgb` uint8 `[T,H,W,3]`, `K`, `frame_ids`, `timestamps_s`, optional `depth_m`.
Use a **matching base bundle and checkpoint**, never a different manifest or a
silently selected default weight. The CLI checks and records the actual SHA256.

```bash
python -m postprocessing infer --input sequence.npz \
  --bundle /path/to/matching-release --checkpoint /path/to/checkpoint.safetensors \
  --expected-sha256 CHECKPOINT_SHA256 --mano-root assets/mano \
  --threshold 0.5 --mode rgb_k --output refined
```

`--backbone` can point to a shared backbone.
For a video, replace `--input` with `--video input.mp4 --calibration camera.json`;
declare `image_model: pinhole_rectified` or `pinhole`, `image_size_hw`, and `K`.
Specify Brown `distortion` coefficients when the RGB needs rectification. Supply
`timestamps_s` for variable-rate video; otherwise the declared/container CFR fps is used.
Python users can call `postprocessing.inference.predict_and_optimize(engine, ...)`
with an already loaded official engine.

The base model runs T8 with stride 8 by default and retains tail frames (pass `--stride 4` for overlapping windows). The optimizer runs once over the **entire supplied sequence**. Outputs are `optimized.npz`, `report.json`, and optional `--snapshots`. Use a new output directory.

## Optional Depth and Native Fisheye

- **Depth**: use `--mode rgb_k_depth` with floating registered camera-Z `depth_m[T,H,W]` in meters (or uint16 `depth_mm` in `infer`). For cached runs pass `--depth sensor.npz`.
- **Native fisheye**: supply a native fisheye calibration JSON via `--calibration`. See [Camera configuration](CAMERAS.md).
