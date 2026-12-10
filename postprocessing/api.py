"""Array API for refining MiroHand predictions."""

import numpy as np

from .contract import validate
from . import kinematics
from .refiner import refine_sequence


def optimize(raw, keypoint_confidence, *, mode='rgb_k', depth_m=None,
             depth_confidence=None, mano_dir, snapshot=None, config=None):
    """Return the refined MANO state and stage diagnostics.

    raw: rotation, beta, wrist, valid, score, joints, direct_uv_canvas,
         raster_affine, K, image_hw, frame_ids, timestamps_s.
    keypoint_confidence: per-joint confidence with shape [T,2,21].
    depth_m: optional registered camera-Z [T,H,W] in meters.
    config: optional refinement stage settings.
    """
    keypoint_confidence = np.asarray(keypoint_confidence)
    validate(raw, keypoint_confidence, mode, depth_m)
    finite = (np.isfinite(raw['rotation']).all((2, 3, 4)) & np.isfinite(raw['beta']).all(2)
              & np.isfinite(raw['wrist']).all(2) & np.isfinite(raw['joints']).all((2, 3)))
    if not finite.all():
        raise ValueError('Nonfinite raw requires explicit finite-canonical seeding; never silently drop slots')
    model = kinematics.make_layer(mano_dir, device='cpu')
    fk = kinematics.MiniMano(model)
    if snapshot is not None:
        snapshot('raw', raw)
    state, rep = refine_sequence(
        raw, keypoint_confidence, fk, config=config, alt_tips=False, snapshot=snapshot,
        depth_m=depth_m, depth_confidence=depth_confidence,
    )
    assert state['valid'][raw['valid']].all()
    joints, vertices = kinematics.geometry(
        model, state['rotation'], state['beta'], state['wrist'], state['valid'], vertices=True,
    )
    state = dict(state, joints_camera_m=joints, vertices_camera_m=vertices, K=raw['K'].copy(),
                 image_hw=raw['image_hw'].copy(), output_frame=np.array('optimization_camera'))
    return state, dict(stages=rep)
