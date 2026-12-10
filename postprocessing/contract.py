"""Validate refinement inputs and camera coordinates."""

import numpy as np


def validate(raw, confidence, mode, depth_m):
    from .camera import pinhole_K
    if mode not in ('rgb', 'rgb_k', 'rgb_k_depth'):
        raise ValueError('mode must be rgb, rgb_k or rgb_k_depth')
    if not isinstance(raw, dict):
        raise TypeError('raw must be a dictionary of arrays')
    if 'mode' in raw and str(raw['mode']) != mode:
        raise ValueError('Requested mode differs from the base prediction mode')
    n = len(raw['wrist'])
    if n < 1:
        raise ValueError('Empty sequence')
    shapes = dict(rotation=(n,2,16,3,3), beta=(n,2,10), wrist=(n,2,3),
                  joints=(n,2,21,3), valid=(n,2), score=(n,2),
                  direct_uv_canvas=(n,2,21,2), raster_affine=(n,3,3),
                  K=(n,3,3), frame_ids=(n,), timestamps_s=(n,), image_hw=(2,))
    for key, shape in shapes.items():
        if key not in raw or np.shape(raw[key]) != shape:
            raise ValueError(f'{key}: expected {shape}')
    if np.asarray(raw['valid']).dtype != np.bool_:
        raise ValueError('valid must be bool [T,2], in [left,right] order')
    if not np.isfinite(raw['timestamps_s']).all() or not np.all(np.diff(raw['timestamps_s']) > 0):
        raise ValueError('timestamps_s must be finite and strictly increasing')
    if not np.isfinite(raw['frame_ids']).all() or not np.all(np.diff(raw['frame_ids']) > 0):
        raise ValueError('frame_ids must be finite and strictly increasing')
    if np.shape(confidence) != (n,2,21) or not np.isfinite(confidence).all() or np.any((confidence<0)|(confidence>1)):
        raise ValueError('Point confidence must be finite [T,2,21] in [0,1]')
    pinhole_K(raw['K'])
    if not np.isfinite(raw['raster_affine']).all() or np.any(np.abs(np.linalg.det(raw['raster_affine'])) < 1e-12):
        raise ValueError('raster_affine must be finite and invertible')
    if np.any(np.asarray(raw['image_hw'])<2):
        raise ValueError('Invalid image_hw')
    for key in ('native_root', 'ray', 'uv3'):
        if key in raw:
            raise ValueError('Unmapped native-sensor field: '+key)
    if not np.isfinite(raw['score']).all() or np.any((raw['score']<0)|(raw['score']>1)):
        raise ValueError('score must be finite probabilities in [0,1]')
    if str(raw.get('output_frame', 'optimization_camera')) != 'optimization_camera':
        raise ValueError('Map native fisheye rays and MANO into optimization_camera first')
    if mode == 'rgb_k_depth':
        if depth_m is None or np.shape(depth_m) != (n,*raw['image_hw']) or not np.issubdtype(np.asarray(depth_m).dtype, np.floating):
            raise ValueError('Depth must be floating point registered camera-Z meters [T,H,W]')
    elif depth_m is not None:
        raise ValueError('Sensor depth is only accepted in rgb_k_depth mode')
