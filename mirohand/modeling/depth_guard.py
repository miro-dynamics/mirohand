"""Bound the metric MCP range before placing a wearer-hand mesh."""

import torch

from ..geometry.central_camera import PINHOLE
from .ray_geometry import minimum_ray_rotation


MAX_MCP_RANGE_M = 2.0
DEFAULT_MCP_RANGE_M = 0.6
DONOR_PRESENCE_THRESHOLD = 0.5


def guard_mcp_range(geometry, camera_model, frame_valid, presence_logit, virtual_root):
    """Use a nearby observation of the same hand when its decoded range is invalid."""
    batch, frames = frame_valid.shape
    shape = (batch, frames, 2)
    raw_range = geometry['range_m'].reshape(shape)
    focal = geometry['focal_px'].reshape(shape)
    ray = geometry['ray'].reshape(*shape, 3)
    root = geometry['root_rotation'].reshape(*shape, 3, 3)

    ray_valid = torch.isfinite(ray).all(-1) & (ray[..., 2] > 0)
    regular = geometry['regular'].reshape(shape) | (camera_model.reshape(batch, frames) == PINHOLE)[..., None]
    valid = (frame_valid[..., None] & ray_valid & regular & torch.isfinite(focal)
             & (focal > 0) & (focal < 100000) & torch.isfinite(raw_range)
             & (raw_range > 0) & (raw_range <= MAX_MCP_RANGE_M))
    donors = (valid & geometry['in_image'].reshape(shape)
              & (presence_logit.sigmoid() >= DONOR_PRESENCE_THRESHOLD))

    frame = torch.arange(frames, device=raw_range.device)
    separation = (frame[:, None] - frame[None, :]).abs()
    distance = torch.where(donors[:, None], separation[None, :, :, None], frames)
    nearest = (distance == distance.amin(2, keepdim=True)) & donors[:, None]
    total = torch.where(nearest, raw_range[:, None], 0).sum(2)
    count = nearest.sum(2)
    replacement = torch.where(count > 0, total / count.clamp_min(1), DEFAULT_MCP_RANGE_M)
    decoded_range = torch.where(valid, raw_range, replacement)

    forward = ray.new_tensor([0.0, 0.0, 1.0])
    safe_ray = torch.where(ray_valid[..., None], ray, forward)
    safe_root = minimum_ray_rotation(safe_ray) @ virtual_root.reshape(*shape, 3, 3)
    root = torch.where(ray_valid[..., None, None], root, safe_root)
    return decoded_range[..., None] * safe_ray, root, decoded_range, valid
