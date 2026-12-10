"""Prepare RGB, camera calibration, and aligned depth for T8 inference."""

from functools import lru_cache

import cv2
import numpy as np

from .bundle import bootstrap
from .geometry.camera import resize_and_pad_intrinsics
from .geometry.central_camera import FISHEYE624


RGB_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)


RGB_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


def _fit_resize(source_hw: tuple[int, int], target_hw: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
    source_h, source_w = source_hw
    target_h, target_w = target_hw
    scale = min(target_w / source_w, target_h / source_h)
    resized_h = max(1, round(source_h * scale))
    resized_w = max(1, round(source_w * scale))
    pad_top = (target_h - resized_h) // 2
    pad_left = (target_w - resized_w) // 2
    return (resized_h, resized_w), (pad_left, pad_top)


def _resize_pad(array: np.ndarray, target_hw: tuple[int, int], interpolation: int, fill: int | float = 0) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
    resized_hw, pad_left_top = _fit_resize(array.shape[:2], target_hw)
    resized = cv2.resize(array, (resized_hw[1], resized_hw[0]), interpolation=interpolation)
    target_h, target_w = target_hw
    pad_left, pad_top = pad_left_top
    if array.ndim == 3:
        output = np.full((target_h, target_w, array.shape[2]), fill, dtype=array.dtype)
    else:
        output = np.full((target_h, target_w), fill, dtype=array.dtype)
    output[pad_top : pad_top + resized_hw[0], pad_left : pad_left + resized_hw[1]] = resized
    return output, resized_hw, pad_left_top


@lru_cache(maxsize=16)
def rectification_maps(hw, matrix_bytes, distortion_bytes):
    matrix = np.frombuffer(matrix_bytes,np.float32).reshape(3,3)
    distortion = np.frombuffer(distortion_bytes,np.float64)
    x,y = cv2.initUndistortRectifyMap(matrix,distortion,None,matrix,(hw[1],hw[0]),cv2.CV_32FC1)
    valid = ((x>=0)&(x<=hw[1]-1)&(y>=0)&(y<=hw[0]-1)).astype(np.uint8)
    return x,y,valid


def _preprocess_rgbd(rgb, depth_mm, K, target_hw, distortion=None):
    """Rectify first, then apply identical full-frame resize/pad to RGB/D/K/masks."""
    hw = rgb.shape[:2]
    pixels = np.ones(hw,np.uint8)
    if distortion is not None:
        if depth_mm is not None:
            raise ValueError('Depth requires rectified inputs')
        x,y,pixels = rectification_maps(tuple(hw),np.asarray(K,np.float32).tobytes(),np.asarray(distortion,np.float64).tobytes())
        rgb = cv2.remap(rgb,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    rgb,resized,pad = _resize_pad(rgb,target_hw,cv2.INTER_AREA)
    pixel_valid,_,_ = _resize_pad(pixels,target_hw,cv2.INTER_NEAREST)
    matrix = resize_and_pad_intrinsics(K,hw,resized,pad)
    # Align OpenCV pixel centers after resize and padding.
    matrix[0,2] += (resized[1]/hw[1]-1)/2
    matrix[1,2] += (resized[0]/hw[0]-1)/2
    depth = np.zeros(target_hw,np.float32)
    depth_valid = np.zeros(target_hw,bool)
    if depth_mm is not None:
        if depth_mm.dtype != np.uint16 or depth_mm.shape != hw:
            raise ValueError('Depth must be aligned uint16 millimeters')
        raw,dhw,dpad = _resize_pad(depth_mm,target_hw,cv2.INTER_NEAREST)
        assert dhw == resized and dpad == pad
        depth = raw.astype(np.float32)/1000
        depth_valid = (raw>0)&pixel_valid.astype(bool)
        depth[~depth_valid] = 0
    rgb = ((rgb.astype(np.float32)/255-RGB_MEAN)/RGB_STD).transpose(2,0,1)
    return rgb,depth,depth_valid,pixel_valid.astype(bool),matrix


def prepare_clip(bundle, rgb, K=None, *, depth_mm=None, depth_m=None,
                 distortion=None, camera_model='pinhole', max_angle=None, mode='full'):
    """RGB uint8 [N,H,W,3], 1<=N<=8. Depth is aligned optical-axis Z-depth.

    K refers to the original image. Use pinhole with optional Brown distortion,
    or Fisheye624 with native intrinsics, 12 lens coefficients and max_angle.
    The returned dictionary has unbatched T8 arrays, including invalid padding.
    """
    bootstrap(bundle)
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3:
        raise ValueError('rgb must be RGB uint8 [N,H,W,3], not BGR or normalized floats')
    n, h, w, _ = rgb.shape
    if not 1 <= n <= 8 or min(h, w) < 2:
        raise ValueError('Provide 1..8 consecutive frames from one recording')
    if mode not in ('auto', 'full', 'rgb', 'rgb_k', 'rgb_k_depth'):
        raise ValueError('Unknown feature mode')
    if camera_model not in ('pinhole', 'fisheye624'):
        raise ValueError('camera_model must be pinhole or fisheye624')
    fisheye = camera_model == 'fisheye624'
    known = K is not None
    if fisheye and not known:
        raise ValueError('Native fisheye requires camera intrinsics')
    if known:
        K = np.asarray(K, np.float32)
        if K.shape == (3, 3):
            K = np.repeat(K[None], n, axis=0)
        if (K.shape != (n, 3, 3) or not np.isfinite(K).all()
                or not np.allclose(K[:, 2], [0, 0, 1])
                or np.any(np.abs(np.linalg.det(K)) < 1e-8)):
            raise ValueError('K must be a finite, invertible affine 3x3 intrinsic matrix')
        if not fisheye and ((K[:, (0, 1), (0, 1)] <= 0).any()
                or not np.allclose(K[:, 0, 1], 0) or not np.allclose(K[:, 1, 0], 0)):
            raise ValueError('Pinhole intrinsics require positive focal lengths and zero skew')
    else:
        K = np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0)
    if depth_mm is not None and depth_m is not None:
        raise ValueError('Supply depth_mm or depth_m, not both')
    depth = depth_mm if depth_mm is not None else depth_m
    if depth is not None:
        depth = np.asarray(depth)
        if not known or depth.shape != (n, h, w):
            raise ValueError('Aligned depth [N,H,W] requires matching real K')
        if depth_mm is not None and depth.dtype != np.uint16:
            raise ValueError('depth_mm must be uint16 millimeters')
        if depth_m is not None and not np.issubdtype(depth.dtype, np.floating):
            raise ValueError('depth_m must be floating point meters')
    if fisheye:
        if depth is not None:
            raise ValueError('Native fisheye inference expects RGB with calibrated rays')
        coefficients = np.asarray(distortion, np.float32)
        if coefficients.shape == (12,):
            coefficients = np.broadcast_to(coefficients, (n, 12))
        angles = np.asarray(max_angle, np.float32)
        if angles.ndim == 0:
            angles = np.full(n, angles, np.float32)
        if (coefficients.shape != (n, 12) or not np.isfinite(coefficients).all()
                or angles.shape != (n,) or not np.isfinite(angles).all()
                or (angles <= 0).any() or (angles > np.pi / 2).any()):
            raise ValueError('Native fisheye requires 12 coefficients and a calibrated max_angle in radians')
    elif distortion is not None:
        distortion = np.asarray(distortion, np.float64)
        if not known or depth is not None or distortion.shape not in ((4,), (5,), (8,), (12,), (14,)):
            raise ValueError('Brown distortion requires real K and RGB without depth')
        if not np.isfinite(distortion).all():
            raise ValueError('Non-finite distortion')
    if mode == 'auto':
        mode = 'full'
    if mode in ('rgb_k', 'rgb_k_depth') and not known:
        raise ValueError('The selected feature mode requires K')
    if mode == 'rgb_k_depth' and depth is None:
        raise ValueError('rgb_k_depth requires depth')
    canvas = (512, 896)
    arrays = dict(rgb=np.zeros((8, 3, *canvas), np.float32),
        frame_valid=np.arange(8) < n, K=np.repeat(np.eye(3, dtype=np.float32)[None], 8, 0),
        K_calibration_valid=np.zeros(8, bool), camera_condition_available=np.zeros(8, bool),
        depth_input_available=np.zeros(8, bool), depth_m=np.zeros((8, 1, *canvas), np.float32),
        depth_pixel_valid=np.zeros((8, *canvas), bool), depth_kind=np.zeros(8, np.int64),
        image_pixel_valid=np.zeros((8, *canvas), bool))
    resized, pad = _fit_resize((h, w), canvas)
    sx, sy = resized[1] / w, resized[0] / h
    affine = np.array([[sx, 0, pad[0] + (sx - 1) / 2],
                       [0, sy, pad[1] + (sy - 1) / 2], [0, 0, 1]], np.float32)
    for i in range(n):
        processed = _preprocess_rgbd(rgb[i], depth[i] if depth_mm is not None else None,
                                    K[i], canvas, None if fisheye else distortion)
        image, d, dv, pixels, matrix = processed
        if depth_m is not None:
            raw = np.where(np.isfinite(depth[i]) & (depth[i] > 0), depth[i], 0).astype(np.float32)
            d, _, _ = _resize_pad(raw, canvas, 0)  # cv2.INTER_NEAREST
            dv = (d > 0) & pixels
            d[~dv] = 0
        if not known:
            matrix = np.array([[896, 0, 447.5], [0, 896, 255.5], [0, 0, 1]], np.float32)
        arrays['rgb'][i], arrays['K'][i] = image, affine @ K[i] if fisheye else matrix
        arrays['depth_m'][i, 0], arrays['depth_pixel_valid'][i] = d, dv
        arrays['image_pixel_valid'][i] = pixels
        arrays['K_calibration_valid'][i] = known
        arrays['camera_condition_available'][i] = known and mode != 'rgb'
        arrays['depth_input_available'][i] = depth is not None and mode in ('full', 'rgb_k_depth')
    arrays['K'][n:] = arrays['K'][n - 1]
    if fisheye:
        arrays.update(geometry_camera_K=arrays['K'], geometry_camera_valid=arrays['K_calibration_valid'],
                      geometry_camera_model=np.zeros(8, np.int64),
                      geometry_camera_distortion=np.zeros((8, 12), np.float32),
                      geometry_camera_max_angle=np.full(8, np.pi / 2 - 1e-4, np.float32))
        arrays['geometry_camera_model'][:n] = FISHEYE624
        arrays['geometry_camera_distortion'][:n] = coefficients
        arrays['geometry_camera_max_angle'][:n] = angles
    geometry = camera_model if known else 'preset_fx_fy_896_cx447.5_cy255.5'
    return arrays, dict(mode=mode, input_hw=[h, w], frames=n,
        rectified=distortion is not None and not fisheye,
        input_rectified_to_canvas=[affine.tolist()] * n, geometry_camera=geometry)
