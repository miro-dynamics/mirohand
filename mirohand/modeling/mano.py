"""Independent left/right MANO layers with wrist-root camera translation."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from ..geometry.mano_compat import enable_legacy_mano_loading
from ..geometry.rotations import matrix_to_axis_angle


class ManoCameraLayer(nn.Module):
    """Run official manopth in native mm, root-center, then place wrist in camera meters."""

    def __init__(
        self,
        mano_root: str | Path,
        fix_left_shapedirs: bool = False,
    ) -> None:
        super().__init__()
        root = Path(mano_root)
        required = [root / "MANO_LEFT.pkl", root / "MANO_RIGHT.pkl"]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Licensed MANO assets missing: {missing}")
        enable_legacy_mano_loading()
        try:
            from manopth.manolayer import ManoLayer
        except ImportError as error:
            raise ImportError("Install the pinned official manopth source before enabling MANO") from error
        self.layers = nn.ModuleList([
            ManoLayer(mano_root=str(root), side="left", use_pca=False, ncomps=45, flat_hand_mean=True),
            ManoLayer(mano_root=str(root), side="right", use_pca=False, ncomps=45, flat_hand_mean=True),
        ])
        if fix_left_shapedirs:
            # Apply left-hand shape basis sign convention.
            with torch.no_grad():
                self.layers[0].th_shapedirs[:, 0, :].mul_(-1)

    def forward(self, rotation_matrices: torch.Tensor, shape: torch.Tensor, wrist_translation_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if rotation_matrices.shape[-3:] != (16, 3, 3):
            raise ValueError(f"Expected [...,2,16,3,3], got {rotation_matrices.shape}")
        leading = rotation_matrices.shape[:-4]
        if rotation_matrices.shape[-4] != 2:
            raise ValueError("MANO hand dimension must be fixed [left,right]")
        vertices_out, joints_out = [], []
        for hand, layer in enumerate(self.layers):
            pose = matrix_to_axis_angle(rotation_matrices[..., hand, :, :, :]).reshape(-1, 48)
            betas = shape[..., hand, :].reshape(-1, 10)
            vertices_mm, joints_mm = layer(pose, betas)
            root_mm = joints_mm[:, :1]
            wrist = wrist_translation_m[..., hand, :].reshape(-1, 1, 3)
            vertices = (vertices_mm - root_mm) / 1000.0 + wrist
            joints = (joints_mm - root_mm) / 1000.0 + wrist
            vertices_out.append(vertices.reshape(*leading, vertices.shape[-2], 3))
            joints_out.append(joints.reshape(*leading, joints.shape[-2], 3))
        return torch.stack(vertices_out, dim=-3), torch.stack(joints_out, dim=-3)
