> **Expected open-source release: December 10, 2026.**

# MiroHand

English | [简体中文](README.zh-CN.md)

**Unified Multimodal Egocentric 3D Hand Reconstruction**

## Feature Highlights

- **Unified multimodal inputs.** One checkpoint supports RGB, camera calibration, and depth without retraining.
- **Crop-free bimanual reconstruction.** Full-image left/right hand modeling handles mutual occlusion and complex interactions.
- **Metric world-space trajectories.** Built-in camera motion estimation or refinement with external SLAM trajectories.
- **SOMA-compatible outputs.** For dexterous hand retargeting and VLA action supervision.

## Benchmarks

Errors are in **mm**; lower is better.

### Camera Space · RGB Only

| Method | ARCTIC Abs MPJPE ↓ | H2O Abs MPJPE ↓ |
| --- | ---: | ---: |
| MiroHand | **36.62** | **18.55** |
| FAH | 50.85 | 57.47 |
| WiLoR | 73.19 | 31.03 |
| ACE-Ego-Hand | 75.21 | 26.79 |
| HaMeR | 85.89 | 36.57 |
| HaWoR | 91.69 | 36.19 |
| EgoHand | 92.67 | 18.85 |
| MINT | 123.63 | 218.83 |

### World-Space Trajectories

| Method | ARCTIC W-MPJPE ↓ | H2O W-MPJPE ↓ |
| --- | ---: | ---: |
| MiroHand · Adapter | **51.31** | **18.61** |
| MiroHand · Standalone | 92.46 | 26.87 |
| FAH | 60.05 | 58.60 |
| HaWoR | 119.77 | 105.17 |
| MINT | 149.63 | 219.85 |

Standalone uses built-in camera motion estimation; Adapter refines external trajectories.

Results and demos: [MiroHand blog](https://mirod.ai/en/blog/mirohand-1-0).
