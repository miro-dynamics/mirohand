"""Rotation representations used for hand pose."""

from __future__ import annotations

import torch
import torch.nn.functional as F


ROWS_6D = "rows"
COLUMNS_6D = "columns"


def matrix_to_rotation_6d(matrix: torch.Tensor, *, convention: str) -> torch.Tensor:
    """Concatenate the first two orthonormal rows or columns of a rotation matrix."""
    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrices, got {matrix.shape}")
    if convention == COLUMNS_6D:
        pair = matrix[..., :, :2].transpose(-1, -2)
    elif convention == ROWS_6D:
        pair = matrix[..., :2, :]
    else:
        raise ValueError(f"Unknown rotation 6D convention: {convention}")
    return pair.reshape(*matrix.shape[:-2], 6)


def rotation_6d_to_matrix(value: torch.Tensor, *, convention: str = ROWS_6D) -> torch.Tensor:
    """Use Gram-Schmidt and a cross product to reconstruct the rows or columns."""
    if value.shape[-1] != 6:
        raise ValueError(f"Expected rotation 6D, got {value.shape}")
    if convention not in (ROWS_6D, COLUMNS_6D):
        raise ValueError(f"Unknown rotation 6D convention: {convention}")
    first = F.normalize(value[..., :3], dim=-1)
    second_raw = value[..., 3:]
    second = F.normalize(second_raw - (first * second_raw).sum(dim=-1, keepdim=True) * first, dim=-1)
    third = torch.cross(first, second, dim=-1)
    return torch.stack((first, second, third), dim=-1 if convention == COLUMNS_6D else -2)


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to axis-angle, including rotations near pi."""

    if matrix.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotation matrices, got {matrix.shape}")
    m00, m01, m02 = matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 0, 2]
    m10, m11, m12 = matrix[..., 1, 0], matrix[..., 1, 1], matrix[..., 1, 2]
    m20, m21, m22 = matrix[..., 2, 0], matrix[..., 2, 1], matrix[..., 2, 2]
    one = torch.ones_like(m00)
    magnitudes = torch.sqrt(torch.stack((
        one + m00 + m11 + m22,
        one + m00 - m11 - m22,
        one - m00 + m11 - m22,
        one - m00 - m11 + m22,
    ), dim=-1).clamp_min(1e-12))
    candidates = torch.stack((
        torch.stack((magnitudes[..., 0].square(), m21 - m12, m02 - m20, m10 - m01), dim=-1),
        torch.stack((m21 - m12, magnitudes[..., 1].square(), m01 + m10, m02 + m20), dim=-1),
        torch.stack((m02 - m20, m01 + m10, magnitudes[..., 2].square(), m12 + m21), dim=-1),
        torch.stack((m10 - m01, m02 + m20, m12 + m21, magnitudes[..., 3].square()), dim=-1),
    ), dim=-2)
    largest = magnitudes.argmax(dim=-1)
    selected = candidates.gather(-2, largest[..., None, None].expand(largest.shape + (1, 4))).squeeze(-2)
    divisor = 2 * magnitudes.gather(-1, largest[..., None])
    quaternion = selected / divisor
    quaternion = torch.where(quaternion[..., :1] < 0, -quaternion, quaternion)
    xyz = quaternion[..., 1:]
    half_sine = torch.linalg.vector_norm(xyz, dim=-1, keepdim=True).clamp_min(1e-12)
    angle = 2 * torch.atan2(half_sine, quaternion[..., :1])
    return xyz * (angle / half_sine)
