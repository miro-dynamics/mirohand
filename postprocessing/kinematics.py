"""MANO forward kinematics in camera coordinates."""

from importlib.util import find_spec
from pathlib import Path
import sys

import numpy as np

PARENTS = [-1, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
ORDER = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20]
TIP_JOINTS = [4, 8, 12, 16, 20]
TIP_VERTICES = [744, 320, 443, 554, 671]


def stable_matrix_to_axis_angle(matrix):
    """Largest-quaternion-component conversion avoids division by sin(theta)."""
    import torch
    m = matrix.float()
    m00, m01, m02 = m[..., 0, :].unbind(-1)
    m10, m11, m12 = m[..., 1, :].unbind(-1)
    m20, m21, m22 = m[..., 2, :].unbind(-1)
    qabs = torch.stack((1 + m00 + m11 + m22, 1 + m00 - m11 - m22,
                        1 - m00 + m11 - m22, 1 - m00 - m11 + m22), -1).clamp_min(0).sqrt()
    candidates = torch.stack((
        torch.stack((qabs[..., 0] ** 2, m21 - m12, m02 - m20, m10 - m01), -1),
        torch.stack((m21 - m12, qabs[..., 1] ** 2, m10 + m01, m02 + m20), -1),
        torch.stack((m02 - m20, m10 + m01, qabs[..., 2] ** 2, m12 + m21), -1),
        torch.stack((m10 - m01, m20 + m02, m21 + m12, qabs[..., 3] ** 2), -1)), -2)
    candidates = candidates / (2 * qabs.clamp_min(.1)[..., :, None])
    index = qabs.argmax(-1)
    q = candidates.gather(-2, index[..., None, None].expand(*index.shape, 1, 4)).squeeze(-2)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    q = torch.where(q[..., :1] < 0, -q, q)
    norm = q[..., 1:].norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(norm, q[..., :1])
    scale = torch.where(norm > 1e-7, angle / norm.clamp_min(1e-12), 2 + norm * norm / 3)
    return q[..., 1:] * scale

def make_layer(mano_dir, device='cpu'):
    import torch

    dependency = Path(__file__).resolve().parents[1] / '_deps' / 'manopth'
    if find_spec('manopth') is None and dependency.is_dir():
        sys.path.insert(0, str(dependency))

    from mirohand.modeling.mano import ManoCameraLayer

    torch.set_num_threads(1)
    return ManoCameraLayer(mano_dir, fix_left_shapedirs=True).to(device).eval().requires_grad_(False)


def geometry(model, r, b, wrist, valid, vertices=False):
    """Decode MANO joints and optional vertices in camera meters."""
    import torch

    device = next(model.buffers()).device
    rotations = np.where(valid[..., None, None, None], r, np.eye(3, dtype='f4'))
    shapes = np.where(valid[..., None], b, 0)
    wrists = np.where(valid[..., None], wrist, [0, 0, .5])
    angles = stable_matrix_to_axis_angle(torch.as_tensor(rotations, device=device, dtype=torch.float32))
    shapes = torch.as_tensor(shapes, device=device, dtype=torch.float32)
    wrists = torch.as_tensor(wrists, device=device, dtype=torch.float32)
    joint_arrays, vertex_arrays = [], []
    for side, layer in enumerate(model.layers):
        with torch.no_grad():
            v, j = layer(angles[:, side].reshape(-1, 48), shapes[:, side])
            v = (v - j[:, :1]) / 1000. + wrists[:, side, None]
            j = (j - j[:, :1]) / 1000. + wrists[:, side, None]
            j[:, TIP_JOINTS] = v[:, TIP_VERTICES]
            joint_arrays.append(j.cpu().numpy())
        if vertices:
            vertex_arrays.append(v.cpu().numpy())
    joints = np.stack(joint_arrays, axis=1)
    joints[~valid] = np.nan
    if vertices:
        mesh = np.stack(vertex_arrays, axis=1)
        mesh[~valid] = np.nan
        return joints, mesh
    return joints


class MiniMano:
    """Decode joints and skinned fingertip vertices with a pre-contracted joint regressor."""

    def __init__(self, model):
        self.aux = []
        for layer in model.layers:
            template = layer.th_v_template.detach().cpu().numpy().astype('f8')[0]
            shapes = layer.th_shapedirs.detach().cpu().numpy().astype('f8')
            regressor = layer.th_J_regressor.detach().cpu().numpy().astype('f8')
            poses = layer.th_posedirs.detach().cpu().numpy().astype('f8')
            weights = layer.th_weights.detach().cpu().numpy().astype('f8')
            self.aux.append((
                regressor @ template,
                (regressor @ shapes.reshape(778, 30)).reshape(16, 3, 10),
                template[TIP_VERTICES], shapes[TIP_VERTICES],
                poses[TIP_VERTICES], weights[TIP_VERTICES],
            ))

    def kinematics(self, r, b, w, cl, alt=False):
        """Return camera-space joints in OpenPose21 order using the same tips for either flag."""
        identity = np.eye(3)
        rotations = np.where(cl[..., None, None, None], r, identity)
        shapes = np.where(cl[..., None], b, 0)
        wrists = np.where(cl[..., None], w, [0, 0, .5])
        hands = []
        for side, (joint_base, joint_shape, tip_base, tip_shape, tip_pose, weights) in enumerate(self.aux):
            rest = joint_base + (shapes[:, side] @ joint_shape.reshape(-1, 10).T).reshape(-1, 16, 3)
            local = rotations[:, side].astype('f8')
            global_rotations = local.copy()
            joints = np.zeros_like(rest)
            for joint, parent in enumerate(PARENTS[1:], 1):
                global_rotations[:, joint] = global_rotations[:, parent] @ local[:, joint]
                offset = rest[:, joint] - rest[:, parent]
                joints[:, joint] = joints[:, parent] + (global_rotations[:, parent] @ offset[..., None])[..., 0]
            tips = (tip_base + (shapes[:, side] @ tip_shape.reshape(15, -1).T).reshape(-1, 5, 3)
                    + ((local[:, 1:] - identity).reshape(-1, 135) @ tip_pose.reshape(15, 135).T).reshape(-1, 5, 3))
            transformed = (global_rotations[:, None] @ (tips[:, :, None] - rest[:, None])[..., None])[..., 0]
            tips = np.einsum('tvnc,vn->tvc', transformed + joints[:, None], weights, optimize=True)
            hands.append(np.concatenate([joints, tips], axis=1)[:, ORDER] + wrists[:, side, None])
        output = np.stack(hands, axis=1)
        output[~cl] = np.nan
        return output
