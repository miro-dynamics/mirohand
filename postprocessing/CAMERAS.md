# Camera contract

## Pinhole

`raw.K` is the calibration of the **source optimization image**, not the resized
model canvas. `raster_affine` maps that image to the canvas; its inverse maps
direct 2D keypoints back. RGB mode still needs geometry K. For distorted pinhole
input, supply Brown coefficients so the base model can rectify the pixels.

## Native FISHEYE624

`infer --calibration camera.json` keeps native fisheye input for the base model.
Refinement uses the direct 2D rays in the declared optimization camera axes.
The MANO root rotation and 3D points are transformed into those same axes. The
target pinhole calibration defines the output projection without resampling RGB.

Required JSON keys (values come from calibration, **not GT fitting**):

| Key | Value |
|---|---|
| `image_model`, `ray_axes` | `fisheye624_native`, `native_sensor` |
| `image_size_hw` | Native `[height,width]` before pixel rotation |
| `K` | Native 3×3 pinhole-form calibration, or per-frame array |
| `distortion` | 12 FISHEYE624 coefficients, or per-frame array |
| `max_angle` | Valid lens half-angle in radians, or per-frame array |
| `image_rotation_cw` | Pixel rotation: 0 / 90 / 180 / 270 degrees |
| `optimization_camera.K` | Target pinhole K, or per-frame array |
| `optimization_camera.R_from_native` | Proper 3×3 rotation, native rays → target axes |
| `optimization_camera.image_size_hw` | Target `[height,width]` |

Pixel rotation transforms image coordinates and K, **not the native ray axes**.
`R_from_native` independently defines the optimizer's 3D frame. Returned states
are in `optimization_camera`, not silently converted back to sensor axes.

The official base range guard is retained. A verified repaired hand is not
rejected merely because its *pre-repair* range-valid flag is false. Unsafe claimed
rays/ranges fail explicitly; no silent detection filtering is performed.
Native-fisheye + Depth is deliberately rejected: its registration is not implemented.

For `cached`, perform this mapping once before calling `optimize`; pass the mapped
2D points with identity `raster_affine` and set `output_frame=optimization_camera`.
Include `direct_ray_opt` and `direct_ray_opt_valid` to use ray-space refinement.
