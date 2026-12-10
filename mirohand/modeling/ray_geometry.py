"""Fixed central-ray geometry, independent of MANO predictions or fitting."""

import torch
from torch.nn import functional as F

from ..geometry.central_camera import pixel_grid


def minimum_ray_rotation(ray):
    """Virtual -> camera rotation; z maps to ray with minimum angle except at -z."""
    ray = F.normalize(ray.float(), dim=-1)
    identity = torch.eye(3, device=ray.device, dtype=ray.dtype).expand(*ray.shape[:-1], 3, 3)

    def forward_rotation(direction):
        x, y, z = direction.unbind(-1)
        zero = torch.zeros_like(x)
        skew = torch.stack((zero, zero, x, zero, zero, y, -x, -y, zero), -1).reshape_as(identity)
        return identity + skew + (skew @ skew)/(1+z).clamp_min(1e-6)[..., None, None]

    regular = forward_rotation(ray)
    flip = ray.new_tensor([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    reflected = ray * ray.new_tensor([1, -1, -1])
    alternate = flip @ forward_rotation(reflected)
    return torch.where((ray[..., 2] < -1+1e-6)[..., None, None], alternate, regular)


class RayField:
    """Shared sampling and depth lifting for calibrated pixel rays."""

    def at(self, uv):
        with torch.autocast(device_type=self.rays.device.type, enabled=False):
            return self._at(uv.float())

    def grid_features(self, grid_hw):
        h, w = self.image_hw
        gh, gw = grid_hw
        grid = pixel_grid(grid_hw, self.rays.device, torch.float32)
        uv = ((grid+.5)*grid.new_tensor((w/gw, h/gh))-.5).reshape(1, -1, 2)
        uv = uv.expand(self.rays.shape[0], -1, -1)
        geometry = self.at(uv)
        valid = geometry["in_image"] & geometry["regular"]
        feature = torch.cat((geometry["ray"], geometry["du"]*(w/gw/2),
                             geometry["dv"]*(h/gh/2), valid[..., None]), -1)
        return uv, torch.where(valid[..., None], feature, 0), valid

    def lift_depth(self, depth, pixel_valid, kind):
        if depth.shape != self.valid.shape or pixel_valid.shape != self.valid.shape:
            raise ValueError("Depth must be aligned to the ray field")
        if kind.shape != (len(depth),) or bool(((kind < 0) | (kind > 1)).any()):
            raise ValueError("depth_kind must be 0 (Z) or 1 (range)")
        rays = self.rays.permute(0, 2, 3, 1)
        z_depth = kind[:, None, None] == 0
        valid = self.valid & pixel_valid.bool() & torch.isfinite(depth) & (depth > 0)
        valid &= ~z_depth | (rays[..., 2] > 1e-4)
        clean = torch.where(valid, depth, 0)
        distance = torch.where(z_depth, clean/rays[..., 2].clamp_min(1e-4), clean)
        return torch.where(valid[..., None], rays*distance[..., None], 0), valid


def decode_virtual(field, root_uv, log_distance, virtual_root, canonical_focal_px):
    if canonical_focal_px <= 0:
        raise ValueError("Canonical focal must be positive")
    geometry = field.at(root_uv)
    distance = log_distance.float().clamp(-8, 8).exp()*geometry["focal_px"]/canonical_focal_px
    return {**geometry, "range_m": distance, "translation": distance[..., None]*geometry["ray"],
            "root_rotation": geometry["rotation"] @ virtual_root.float()}
