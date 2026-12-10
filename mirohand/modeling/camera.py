"""One fixed camera C for conditioning, decode, targets and reprojection.

Calibration existence and feature dropout are deliberately different contracts.
No calibration is estimated by the network and no GT hand geometry is read here.
"""

import math

import torch
from torch import nn

from ..geometry.central_camera import CentralCamera, PINHOLE

MIDDLE_MCP = 9  # MANO-to-standard-21 order: wrist, thumb, index, middle, ring, pinky.
DEFAULT_CAMERA = {"preset_focal_factor": 1.0, "preset_center_fraction": [0.5, 0.5]}


def camera_options(options=None):
    result = dict(DEFAULT_CAMERA)
    if options:
        if set(options) - set(result):
            raise ValueError("Unknown preset-camera option")
        result.update(options)
    f, center = result["preset_focal_factor"], result["preset_center_fraction"]
    if not math.isfinite(f) or f <= 0 or len(center) != 2 or not all(math.isfinite(x) for x in center):
        raise ValueError("Invalid fixed preset camera")
    return result


@torch.no_grad()
def select_camera(batch, options=None):
    """Select real calibration when it exists, irrespective of condition dropout.

    Preferred metadata is geometry_camera_*. Existing camera_* adapters are
    accepted, followed by supervision_camera_* or a plain pinhole K. A declared
    metadata family is authoritative; invalid frames use the registered preset.
    """
    options = camera_options(options)
    b, t, _, h, w = batch["rgb"].shape
    frame = batch["frame_valid"].bool()
    if frame.shape != (b, t):
        raise ValueError("frame_valid must be [B,T]")
    device = frame.device
    prefix = next((p for p in ("geometry_camera", "camera", "supervision_camera")
                   if p+"_model" in batch), None)
    pixels = batch.get("image_pixel_valid", torch.ones((b, t, h, w), device=device, dtype=torch.bool)).bool()
    preset = torch.eye(3, device=device, dtype=torch.float32).repeat(b, t, 1, 1)
    preset[..., 0, 0] = preset[..., 1, 1] = max(h, w)*options["preset_focal_factor"]
    preset[..., 0, 2] = w*options["preset_center_fraction"][0]-.5
    preset[..., 1, 2] = h*options["preset_center_fraction"][1]-.5
    zero_model = torch.zeros_like(frame, dtype=torch.long)
    zero_distortion = preset.new_zeros((b, t, 12))
    default_angle = preset.new_full((b, t), math.pi/2-1e-4)
    if prefix:
        required = [prefix+s for s in ("_K", "_model", "_distortion", "_max_angle", "_valid")]
        if any(key not in batch for key in required):
            raise ValueError(f"Incomplete camera metadata: {prefix}")
        real = batch[prefix+"_valid"].bool() & frame
        k, model = batch[prefix+"_K"].float(), batch[prefix+"_model"].long()
        distortion, angle = batch[prefix+"_distortion"].float(), batch[prefix+"_max_angle"].float()
        support = batch.get(prefix+"_pixel_valid", pixels).bool() & pixels
    else:
        real = batch.get("K_calibration_valid", batch.get("K_supervision_valid", frame if "K" in batch else ~frame)).bool() & frame
        if bool(real.any()) and "K" not in batch:
            raise ValueError("Calibration is marked valid but K is missing")
        k, model = batch.get("K", preset).float(), zero_model
        distortion, angle, support = zero_distortion, default_angle, pixels
    k = torch.where(real[..., None, None], k, preset).detach()
    model = torch.where(real, model, zero_model)
    distortion = torch.where(real[..., None], distortion, zero_distortion).detach()
    angle = torch.where(real, angle, default_angle).detach()
    support = torch.where(real[..., None, None], support, pixels) & frame[..., None, None]
    camera = CentralCamera(k.reshape(-1, 3, 3), model.reshape(-1), distortion.reshape(-1, 12),
                           angle.reshape(-1), (h, w), support.reshape(-1, h, w), frame.reshape(-1))
    requested = batch.get("camera_condition_available", batch.get("camera_input_available",
                          batch.get("K_input_available", frame))).bool() & frame
    return camera, real, requested


def camera_metadata(camera, b, t):
    return {"geometry_camera_K": camera.K.reshape(b, t, 3, 3),
            "geometry_camera_model": camera.model.reshape(b, t),
            "geometry_camera_distortion": camera.distortion.reshape(b, t, 12),
            "geometry_camera_max_angle": camera.max_angle.reshape(b, t)}


def place_middle_mcp(mano_layer, rotations, shape, anchor):
    """Shift the entire MANO mesh rigidly, preserving the legacy wrist interface."""
    vertices, joints = mano_layer(rotations, shape, torch.zeros_like(anchor))
    shift = anchor-joints[..., MIDDLE_MCP, :]
    joints, vertices = joints+shift[..., None, :], vertices+shift[..., None, :]
    return vertices, joints, joints[..., 0, :]


class RayFourier(nn.Module):
    def __init__(self, bands=6):
        super().__init__()
        if bands < 1:
            raise ValueError("At least one Fourier band is required")
        self.register_buffer("frequencies", math.pi*2**torch.arange(bands, dtype=torch.float32))
        self.output_dim = 3+6*bands

    def forward(self, rays):
        angles = rays.float()[..., None]*self.frequencies
        return torch.cat((rays.float(), angles.sin().flatten(-2), angles.cos().flatten(-2)), -1)


class RayTokenEncoder(nn.Module):
    def __init__(self, dim, bands=6):
        super().__init__()
        self.fourier = RayFourier(bands)
        self.project = nn.Sequential(nn.Linear(self.fourier.output_dim+7, dim//2), nn.GELU(),
                                     nn.Linear(dim//2, dim), nn.LayerNorm(dim))

    def forward(self, geometry):
        return self.project(torch.cat((self.fourier(geometry[..., :3]), geometry[..., 3:]), -1))
