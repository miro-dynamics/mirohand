<h1 align="center">MiroHand: A Unified Multimodal Model for Egocentric Hand Reconstruction</h1>

<p align="center">
  Yifan Wu<sup>*</sup>, Boran Wang<sup>*</sup>, Zijing Yang<sup>*</sup>, Yuyang Yang, Jianibieke Adalibieke, Jiaxi Jiang, Taku Komura, Zhouyingcheng Liao<sup>†</sup>, Wenjia Wang<sup>†</sup><br>
  Miro Dynamics · The University of Hong Kong · ETH Zurich<br>
  <sub><sup>*</sup> 核心贡献者 · <sup>†</sup> 项目负责人</sub>
</p>

<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>

<p align="center"><a href="https://mirod.ai/blog/mirohand-1-0"><img src="https://img.shields.io/badge/%F0%9F%8C%90_%E9%A1%B9%E7%9B%AE%E4%B8%BB%E9%A1%B5-254B68" alt="项目主页" height="20"></a> <a href="https://huggingface.co/miro-dynamics/MiroHand/tree/main/weights"><img src="https://img.shields.io/badge/Hugging_Face-3F3210?logo=huggingface&amp;logoColor=FFD21E" alt="Hugging Face" height="20"></a> <a href="https://arxiv.org/pdf/2612.18207"><img src="https://img.shields.io/badge/%F0%9F%93%84_%E8%AE%BA%E6%96%87-B31B1B" alt="论文" height="20"></a></p>

![MiroHand 论文概览，展示多模态输入、世界坐标系手部重建和基准结果](docs/assets/teaser.png)

MiroHand 从第一视角视频恢复拍摄者左右手的米制三维运动。MiroHand 1.0 在当前相机坐标系下输出每只手的 MANO 网格及 21 个关节。

## <img src="docs/assets/icons/newspaper.png" width="24" height="24" valign="middle" alt=""> 新闻

- **2026 年 12 月 14 日** · 正式发布 MiroHand 论文。[论文](https://arxiv.org/pdf/2612.18207)
- **2026 年 12 月 11 日** · 正式发布 MiroHand 推理代码和模型权重。[模型权重](#模型权重)

## <img src="docs/assets/icons/list-checks.png" width="24" height="24" valign="middle" alt=""> 待办

- [ ] 发布直接输出 SOMA 手部重建结果的模型。
- [ ] 持续发布改进版模型权重。

## <img src="docs/assets/icons/sparkles.png" width="24" height="24" valign="middle" alt=""> 功能亮点

- **多模态输入。** 同一套权重支持 RGB 视频，也能利用可用的相机标定和对齐深度。
- **全图双手重建。** 基模从全图同时预测左右手，支持包含双手相互遮挡的片段。
- **世界坐标系轨迹。** 项目展示了通过估计相机运动或细化外部 SLAM 轨迹来恢复三维手部运动的结果。[世界坐标系演示](https://mirod.ai/blog/mirohand-1-0)
- **SOMA 手部重建（即将发布）。** 模型直接从第一视角视频预测 SOMA 手部结果。

## <img src="docs/assets/icons/boxes.png" width="24" height="24" valign="middle" alt=""> 模型权重

### <img src="docs/assets/icons/hand.png" width="20" height="20" valign="middle" alt=""> MiroHand 模型

| 模型 | 主干网络 | 推理功能 | 权重 |
| --- | --- | --- | --- |
| MiroHand 1.0 | Wan2.2 | 相机坐标系下的手部重建 | [编码器](https://huggingface.co/miro-dynamics/MiroHand/blob/main/weights/mirohand-1.0-encoder.onnx) · [解码器](https://huggingface.co/miro-dynamics/MiroHand/blob/main/weights/mirohand-1.0-heads.onnx) |
| MiroHand 相机位姿估计版 | Wan2.2 | 内置相机外参预测 | **Coming Soon（即将发布）** |

### <img src="docs/assets/icons/layers.png" width="20" height="20" valign="middle" alt=""> 推理所需资产

| 用途 | 权重 |
| --- | --- |
| Wan 编码器 | [Wan2.2-Fun-5B-Control DiT](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control/blob/b8bc1a65ab71d054ba4636dc0dac104aa4df2686/diffusion_pytorch_model.safetensors) · [Wan2.2 VAE](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control/blob/b8bc1a65ab71d054ba4636dc0dac104aa4df2686/Wan2.2_VAE.pth) |
| 手部网格 | [MANO 左右手模型](https://mano.is.tue.mpg.de/download.php) |

## <img src="docs/assets/icons/download.png" width="24" height="24" valign="middle" alt=""> 安装

使用 Python 3.11、Git 和支持 BF16 的 CUDA GPU。

```bash
git clone https://github.com/miro-dynamics/mirohand.git MiroHand
cd MiroHand
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_weights.py
```

安装脚本下载 MiroHand 1.0 ONNX 编码器、解码器及其外部数据文件，并按清单下载 Wan 基础权重。编码器已包含固定的 Wan 条件张量。安装时校验所有文件的 SHA256。下载和 Hugging Face 缓存约需 26 GB 磁盘。将按许可取得的 `MANO_LEFT.pkl` 和 `MANO_RIGHT.pkl` 放在 `assets/mano/`，或通过 `--mano-root` 指定目录。[资产清单](manifest.json) · [MANO 下载](https://mano.is.tue.mpg.de/download.php)

## <img src="docs/assets/icons/play.png" width="24" height="24" valign="middle" alt=""> 推理

### <img src="docs/assets/icons/video.png" width="20" height="20" valign="middle" alt=""> 视频推理

```bash
python infer_video.py --video input.mp4 --output results/hands.npz
```

有标定时加 `--camera-json camera.json`。针孔相机的 `K` 使用输入视频的像素坐标，可提供一个矩阵或每帧一个矩阵。缺少标定时，解码使用预设针孔相机。视频按连续不重叠的 8 帧窗口处理，输出裁掉尾部补帧。

### <img src="docs/assets/icons/file-input.png" width="20" height="20" valign="middle" alt=""> 片段推理

```bash
python inference.py --input clip.npz --output results/clip.npz
```

| NPZ 字段 | 格式 |
| --- | --- |
| `rgb` | 1–8 帧 uint8 RGB，`[T,H,W,3]` |
| `K` | 可选内参，`[3,3]` 或 `[T,3,3]`，使用输入图像像素坐标 |
| `depth_m` 或 `depth_mm` | 可选对齐光轴深度，`[T,H,W]`，浮点米或 uint16 毫米，需提供对应的 `K` |

原生鱼眼 RGB 使用 `camera_model="fisheye624"`、与输入方向匹配的 `K`、Aria 顺序的 12 个 `distortion` 系数和弧度制的 `max_angle`。片段 NPZ 和视频相机 JSON 均支持这些字段。RGB-D 使用已校正的针孔图像。

默认 `full` 使用可用模态。显式指定 `--mode rgb`、`rgb_k` 或 `rgb_k_depth` 选择输入模态时，用 `--presence-threshold` 指定显示阈值。`rgb` 模式仍可使用传入的相机标定做几何解码。

### <img src="docs/assets/icons/code-xml.png" width="20" height="20" valign="middle" alt=""> Python 接口

在仓库根目录可直接调用同一个预测器，传入 1–8 帧 RGB 和可选相机内参。

```python
from mirohand import MiroHandInference

predictor = MiroHandInference()
predictions, metadata = predictor.predict_clip(rgb, K=K)
```

### <img src="docs/assets/icons/sliders-horizontal.png" width="20" height="20" valign="middle" alt=""> 后处理

后处理使用 MiroHand 自身的二维关键点、逐关节热力图置信度和可选注册深度来细化整段 MANO 序列。请使用对应发布清单中的权重与 SHA256。[后处理配置](postprocessing/README.zh-CN.md) · [相机配置](postprocessing/CAMERAS.md)

```bash
python -m postprocessing infer --video input.mp4 --calibration camera.json \
  --bundle . --checkpoint /path/to/checkpoint --expected-sha256 CHECKPOINT_SHA256 \
  --mano-root assets/mano --threshold 0.5 \
  --mode rgb_k --output results/postprocessed
```

输出目录中的 `raw.npz` 保存基模预测，`optimized.npz` 保存细化后的网格和关节。[后处理指南](postprocessing/README.zh-CN.md)

## <img src="docs/assets/icons/file-output.png" width="24" height="24" valign="middle" alt=""> 输出

单独运行视频或片段推理时，输出包含左右手各 21 个关节及 778 个网格顶点，单位为米。二维关节 `direct_uv_px` 对应 512 × 896 画布。渲染时使用 `display_keep` 筛选手。JSON 记录预处理变换和视频窗口边界。

`mcp_range_m` 是相机到中指 MCP 的距离，单位为米。`mcp_range_valid` 标记原始解码距离是否通过检查。放置 MANO 网格前，推理检查 MCP 射线几何，并将解码距离限制在 2 m 内。检查失败时，从同一个 8 帧窗口中选取同一只手最近的有效观测。候选观测须在画面内且 presence 分数至少为 0.5。等距时取平均，找不到符合条件的观测时使用 0.6 m。

## <img src="docs/assets/icons/folder-tree.png" width="24" height="24" valign="middle" alt=""> 仓库结构

| 路径 | 职责 |
| --- | --- |
| [`infer_video.py`](infer_video.py)、[`inference.py`](inference.py) | 视频和片段推理的命令行入口。 |
| [`mirohand/`](mirohand/) | Python 预测接口、预处理、视频分窗和 CLI 实现。默认 ONNX 推理使用 Wan VAE，可选 PyTorch 检查点使用 ACE/Wan 编码器。 |
| [`postprocessing/`](postprocessing/) | 使用 MiroHand 关键点、逐关节热力图置信度和可选注册深度细化 MANO 序列。 |
| [`manifest.json`](manifest.json)、[`download_weights.py`](download_weights.py) | 固定版本的基模资产清单及下载脚本。 |

## <img src="docs/assets/icons/scale.png" width="24" height="24" valign="middle" alt=""> 许可证

MiroHand 自有代码与模型权重采用 MiroHand Model and Code License 1.0。商业授权请联系 <contact@mirod.ai>。第三方组件适用各自的许可证。[许可证](LICENSE) · [第三方组件](postprocessing/THIRD_PARTY.md)

## <img src="docs/assets/icons/handshake.png" width="24" height="24" valign="middle" alt=""> 致谢

MiroHand 使用 Wan2.2 视频主干。感谢 Wan 团队发布代码和模型。[Wan2.2](https://github.com/Wan-Video/Wan2.2)
