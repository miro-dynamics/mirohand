> **预计开源时间：2026 年 12 月 10 日。**

# MiroHand

[English](README.md) | 简体中文

**统一多模态第一视角 3D 双手重建**

## Feature Highlights

- **统一多模态**：一套权重支持 RGB、相机标定与深度输入，无需重训。
- **无框双手重建**：全图解析左右手，适应双手遮挡与复杂交互。
- **真实尺度世界轨迹**：支持内置相机运动预测或外部 SLAM 精修。
- **SOMA 兼容输出**：用于灵巧手重定向与 VLA 动作监督。

## Benchmarks

误差单位为 **mm**，越低越好。

### 相机空间 · 纯 RGB

| 方法 | ARCTIC Abs MPJPE ↓ | H2O Abs MPJPE ↓ |
| --- | ---: | ---: |
| MiroHand | **36.62** | **18.55** |
| FAH | 50.85 | 57.47 |
| WiLoR | 73.19 | 31.03 |
| ACE-Ego-Hand | 75.21 | 26.79 |
| HaMeR | 85.89 | 36.57 |
| HaWoR | 91.69 | 36.19 |
| EgoHand | 92.67 | 18.85 |
| MINT | 123.63 | 218.83 |

### 世界坐标系轨迹

| 方法 | ARCTIC W-MPJPE ↓ | H2O W-MPJPE ↓ |
| --- | ---: | ---: |
| MiroHand · Adapter | **51.31** | **18.61** |
| MiroHand · Standalone | 92.46 | 26.87 |
| FAH | 60.05 | 58.60 |
| HaWoR | 119.77 | 105.17 |
| MINT | 149.63 | 219.85 |

Standalone 使用内置相机运动预测；Adapter 使用外部轨迹精修。

数据与演示来自 [MiroHand 博客](https://mirod.ai/en/blog/mirohand-1-0)。
