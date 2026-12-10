# MiroHand 后处理

使用 MiroHand 自身的二维关键点、逐关节热力图置信度和可选注册深度细化 MANO。[English](README.md)

## 快速使用

复用基模环境，在仓库根目录运行以下命令。

```bash
python -m pip install -r postprocessing/requirements.txt
python -m postprocessing.tests
python -m postprocessing cached --input raw.npz --evidence own_points.npz \
  --mano-root assets/mano --mode rgb_k --output refined
```

使用 `python download_weights.py` 安装固定版本的依赖，并自行提供授权的
`MANO_LEFT.pkl` 和 `MANO_RIGHT.pkl`。[第三方组件](THIRD_PARTY.md)

```python
from postprocessing import optimize, entropy_confidence

result, report = optimize(
    raw, entropy_confidence(heatmap_logits), mano_dir="assets/mano", mode="rgb_k",
)
```

完整输入字段见 [英文 README](README.md)。
`raw` 保存 MANO 旋转/形状/平移、关节、检出掩码、直出 2D 点、画布变换、
源图 K、帧号及时间戳。左右手顺序固定，三维单位为米。
点置信度来自完整 heatmap 的归一化熵，不能用手部 presence 分数代替。

## 直接接基模

```bash
python -m postprocessing infer --input sequence.npz \
  --bundle /path/to/matching-release --checkpoint /path/to/checkpoint.safetensors \
  --expected-sha256 CHECKPOINT_SHA256 --mano-root assets/mano \
  --threshold 0.5 --mode rgb_k --output refined
```

输入为 RGB uint8 图像序列、源图 K、真实帧号/时间戳，以及可选注册深度。
Python 可直接传入已加载的官方 engine，调用
`postprocessing.inference.predict_and_optimize`。
基模默认以步长 8 运行 T8 推理并保留尾帧（可传 `--stride 4` 使用重叠窗口）。后处理对**整段输入**一次执行，不按 T8 重置。使用与权重匹配的发布 bundle。
视频可改用 `--video input.mp4 --calibration camera.json`。针孔 JSON 声明
`image_model: pinhole_rectified` 或 `pinhole`，并提供 `image_size_hw` 与 `K`。
图像需要去畸变时填写 Brown `distortion` 系数。变帧率视频须提供逐帧时间戳。

## 可选深度与原生鱼眼

- **深度**：使用 `--mode rgb_k_depth`，提供与源图注册的浮点相机 Z 深度（米，推理输入也支持 uint16 毫米 `depth_mm`）；缓存模式加 `--depth sensor.npz`。
- **鱼眼**：通过 `--calibration` 传入原生鱼眼标定 JSON，详见 [相机说明](CAMERAS.md)。

输出 `optimized.npz` / `report.json`；加 `--snapshots` 保存中间节点。
最终关节/顶点由最终 MANO 参数重新生成。输出目录必须是新目录。
