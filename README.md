<h1 align="center">MiroHand: A Unified Multimodal Model for Egocentric Hand Reconstruction</h1>

<p align="center">
  Yifan Wu<sup>*</sup>, Boran Wang<sup>*</sup>, Zijing Yang<sup>*</sup>, Yuyang Yang, Jianibieke Adalibieke, Jiaxi Jiang, Taku Komura, Zhouyingcheng Liao<sup>†</sup>, Wenjia Wang<sup>†</sup><br>
  Miro Dynamics · The University of Hong Kong · ETH Zurich<br>
  <sub><sup>*</sup> Core contributor · <sup>†</sup> Project lead</sub>
</p>

<p align="center"><strong>English</strong> · <a href="README.zh-CN.md">简体中文</a></p>

<p align="center"><a href="https://mirod.ai/en/blog/mirohand-1-0"><img src="https://img.shields.io/badge/%F0%9F%8C%90_Project_Page-254B68" alt="Project Page" height="20"></a> <a href="https://huggingface.co/miro-dynamics/MiroHand/tree/main/weights"><img src="https://img.shields.io/badge/Hugging_Face-3F3210?logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face" height="20"></a> <a href="https://arxiv.org/pdf/2612.18207"><img src="https://img.shields.io/badge/%F0%9F%93%84_Paper-B31B1B" alt="Paper" height="20"></a></p>

![MiroHand paper teaser showing multimodal inputs, world-space hand reconstruction, and benchmark results](docs/assets/teaser.png)

MiroHand recovers the wearer's left and right hands in metric 3D from first-person footage. MiroHand 1.0 predicts a MANO mesh and 21 joints for each hand in the current camera frame.

## <img src="docs/assets/icons/newspaper.png" width="24" height="24" valign="middle" alt=""> News

- **December 14, 2026** · We released the MiroHand paper on arXiv. [Paper](https://arxiv.org/pdf/2612.18207)
- **December 11, 2026** · We released the MiroHand inference code and model checkpoints. [Model Zoo](#model-zoo)

## <img src="docs/assets/icons/list-checks.png" width="24" height="24" valign="middle" alt=""> To do

- [ ] Release the model with direct SOMA hand predictions.
- [ ] Publish improved model checkpoints as they become available.

## <img src="docs/assets/icons/sparkles.png" width="24" height="24" valign="middle" alt=""> Feature Highlights

- **Flexible sensor inputs.** A single checkpoint accepts RGB video and can use camera calibration and aligned depth when available.
- **Full-frame reconstruction of both hands.** The base predictor models the left and right hands together, including when one hand obscures the other.
- **World-space motion.** The broader project demonstrates 3D hand trajectories using estimated camera motion or a refined external SLAM trajectory. [World-space demos](https://mirod.ai/en/blog/mirohand-1-0)
- **SOMA hand reconstruction (Coming Soon).** The model directly predicts SOMA hand outputs from egocentric video.

## <img src="docs/assets/icons/boxes.png" width="24" height="24" valign="middle" alt=""> Model Zoo

### <img src="docs/assets/icons/hand.png" width="20" height="20" valign="middle" alt=""> MiroHand checkpoints

| Model | Backbone | Inference | Weights |
| --- | --- | --- | --- |
| MiroHand 1.0 | Wan2.2 | Camera-space hand reconstruction | [Encoder](https://huggingface.co/miro-dynamics/MiroHand/blob/main/weights/mirohand-1.0-encoder.onnx) · [Decoder](https://huggingface.co/miro-dynamics/MiroHand/blob/main/weights/mirohand-1.0-heads.onnx) |
| MiroHand with camera pose estimation | Wan2.2 | Built-in camera extrinsics prediction | **Coming Soon** |

### <img src="docs/assets/icons/layers.png" width="20" height="20" valign="middle" alt=""> Inference assets

| Use | Model weights |
| --- | --- |
| Wan encoder | [Wan2.2-Fun-5B-Control DiT](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control/blob/b8bc1a65ab71d054ba4636dc0dac104aa4df2686/diffusion_pytorch_model.safetensors) · [Wan2.2 VAE](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control/blob/b8bc1a65ab71d054ba4636dc0dac104aa4df2686/Wan2.2_VAE.pth) |
| Hand mesh | [MANO Left and Right](https://mano.is.tue.mpg.de/download.php) |

## <img src="docs/assets/icons/download.png" width="24" height="24" valign="middle" alt=""> Installation

Use Python 3.11, Git, and a CUDA GPU with BF16 support.

```bash
git clone https://github.com/miro-dynamics/mirohand.git MiroHand
cd MiroHand
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_weights.py
```

Setup downloads the MiroHand 1.0 ONNX encoder, decoder, their external data files, and the pinned Wan base assets. The encoder includes the fixed Wan conditioning tensor. Setup verifies SHA256 for all files. Allow about 26 GB for the downloaded assets and the Hugging Face cache. Place `MANO_LEFT.pkl` and `MANO_RIGHT.pkl` under `assets/mano/`, or pass their directory with `--mano-root`. [Asset manifest](manifest.json) · [MANO downloads](https://mano.is.tue.mpg.de/download.php)

## <img src="docs/assets/icons/play.png" width="24" height="24" valign="middle" alt=""> Inference

### <img src="docs/assets/icons/video.png" width="20" height="20" valign="middle" alt=""> Video inference

```bash
python infer_video.py --video input.mp4 --output results/hands.npz
```

For a calibrated recording, add `--camera-json camera.json`. For pinhole video, set `K` to a 3 × 3 matrix or one matrix per frame, in input video pixels. Without calibration, the model decodes with a preset pinhole camera. Video inference runs on consecutive eight-frame windows and trims padded frames at the end.

### <img src="docs/assets/icons/file-input.png" width="20" height="20" valign="middle" alt=""> Clip inference

```bash
python inference.py --input clip.npz --output results/clip.npz
```

| NPZ field | Format |
| --- | --- |
| `rgb` | 1–8 uint8 RGB frames, `[T,H,W,3]` |
| `K` | Optional intrinsics `[3,3]` or `[T,3,3]` in input pixels |
| `depth_m` or `depth_mm` | Optional optical-axis depth aligned to RGB, `[T,H,W]`. Use floating-point meters or uint16 millimeters and supply the matching `K`. |

For native fisheye RGB, provide `camera_model="fisheye624"`, the corresponding affine `K`, 12 Aria-order `distortion` coefficients, and the calibrated `max_angle` in radians. The same fields work in the clip NPZ and the video camera JSON. Use rectified pinhole images for aligned depth.

The default `full` mode passes the available modalities. To select specific conditioning inputs with `--mode rgb`, `rgb_k`, or `rgb_k_depth`, provide a presence threshold with `--presence-threshold`. Supplied calibration still controls geometric decoding in `rgb` mode.

### <img src="docs/assets/icons/code-xml.png" width="20" height="20" valign="middle" alt=""> Python API

From the repository root, call the same predictor with 1–8 RGB frames and optional intrinsics.

```python
from mirohand import MiroHandInference

predictor = MiroHandInference()
predictions, metadata = predictor.predict_clip(rgb, K=K)
```

### <img src="docs/assets/icons/sliders-horizontal.png" width="20" height="20" valign="middle" alt=""> Post-processing

The optional sequence optimizer refines MANO with MiroHand's own 2D keypoints, per-joint heatmap confidence, and optional registered depth. Use the checkpoint and SHA256 from the matching manifest. [Post-processing setup](postprocessing/README.md#setup) · [Camera configuration](postprocessing/CAMERAS.md)

```bash
python -m postprocessing infer --video input.mp4 --calibration camera.json \
  --bundle . --checkpoint /path/to/checkpoint --expected-sha256 CHECKPOINT_SHA256 \
  --mano-root assets/mano --threshold 0.5 \
  --mode rgb_k --output results/postprocessed
```

The output directory contains the base predictions in `raw.npz` and the refined meshes and joints in `optimized.npz`. [Post-processing guide](postprocessing/README.md)

## <img src="docs/assets/icons/file-output.png" width="24" height="24" valign="middle" alt=""> Outputs

The standalone video and clip inference scripts write the following NPZ fields.

| NPZ field | Shape | Coordinates |
| --- | --- | --- |
| `joints_camera` | `[T,2,21,3]` | Camera frame, meters |
| `vertices_camera` | `[T,2,778,3]` | Camera frame, meters |
| `direct_uv_px` | `[T,2,21,2]` | 512 × 896 model canvas, pixels |
| `display_keep` | `[T,2]` | Presence mask for rendering |
| `mcp_range_m` | `[T,2]` | Distance from the camera to the middle-finger MCP, in meters |
| `mcp_range_valid` | `[T,2]` | True if the decoded distance passed validation |

The hand order is left, right. The NPZ also contains MANO pose, shape, and presence scores. The JSON sidecar records preprocessing and, for video, window boundaries.

Before placing the MANO mesh, inference checks the MCP ray geometry and bounds the decoded distance to 2 m. When a distance fails this check, inference uses the nearest valid in-image distance for the same hand within the eight-frame window with a presence score of at least 0.5. It averages ties and uses 0.6 m when the window has no eligible observation. Use `mcp_range_valid` to identify substituted distances and `display_keep` to check hand presence.

## <img src="docs/assets/icons/folder-tree.png" width="24" height="24" valign="middle" alt=""> Repository layout

| Path | Role |
| --- | --- |
| [`infer_video.py`](infer_video.py), [`inference.py`](inference.py) | Command-line entry points for video and clip inference. |
| [`mirohand/`](mirohand/) | Python predictor, input preprocessing, video windowing, and CLI implementation. The default ONNX path uses the Wan VAE. Optional PyTorch checkpoints use the ACE/Wan encoder. |
| [`postprocessing/`](postprocessing/) | Sequence-level MANO refinement with MiroHand keypoints, per-joint heatmap confidence, and optional registered depth. |
| [`manifest.json`](manifest.json), [`download_weights.py`](download_weights.py) | Pinned base assets and the downloader that installs them. |

## <img src="docs/assets/icons/scale.png" width="24" height="24" valign="middle" alt=""> License

MiroHand-owned code and model weights are released under the MiroHand Model and Code License 1.0. For commercial licensing inquiries, contact <contact@mirod.ai>. Third-party components retain their respective licenses. [License](LICENSE) · [Third-party components](postprocessing/THIRD_PARTY.md)

## <img src="docs/assets/icons/handshake.png" width="24" height="24" valign="middle" alt=""> Acknowledgments

MiroHand uses the Wan2.2 video backbone. We thank the Wan team for releasing their code and models. [Wan2.2](https://github.com/Wan-Video/Wan2.2)
