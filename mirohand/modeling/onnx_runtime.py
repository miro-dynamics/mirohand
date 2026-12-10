"""ONNX Runtime for the MiroHand-owned encoder and hand decoder."""

import numpy as np
import torch
from safetensors import safe_open
from torch import nn

from ..geometry.mano_mean import mano_pkl_mean
from ..geometry.rotations import COLUMNS_6D, matrix_to_rotation_6d, rotation_6d_to_matrix
from ..preprocessing import RGB_MEAN, RGB_STD
from .camera import camera_metadata, place_middle_mcp, select_camera
from .depth_guard import guard_mcp_range
from .mano import ManoCameraLayer
from .mixed_rays import fixed_ray_field
from .ray_geometry import decode_virtual
from .wan_vae import encode_wan_clip, load_wan_vae


GRID_LEVELS = ((32, 56), (16, 28), (8, 14))
WAN_PREFIX = 'core.vision.dit.'
PRESET = dict(preset_focal_factor=1., preset_center_fraction=[.5, .5])
FOCAL = 1000.


def run_graph(session, inputs, device, frozen=None):
    index = device.index or 0
    binding = session.io_binding()
    keep = {}
    for info in session.get_inputs():
        condition = frozen is not None and info.name in frozen
        tensor = frozen[info.name] if condition else inputs[info.name].contiguous()
        keep[info.name] = tensor
        dtype = np.bool_ if tensor.dtype == torch.bool else np.float32
        binding.bind_input(info.name, 'cuda', index, dtype, tuple(tensor.shape), tensor.data_ptr())
    names = [value.name for value in session.get_outputs()]
    for name in names:
        binding.bind_output(name, 'cpu')
    torch.cuda.synchronize(device)
    session.run_with_iobinding(binding)
    return {name: torch.from_numpy(value).to(device)
            for name, value in zip(names, binding.copy_outputs_to_cpu(), strict=True)}


class OnnxMiroHand(nn.Module):
    def __init__(self, paths, backbone, video_config, mano_root, architecture, device):
        super().__init__()
        import onnxruntime as ort

        mean, hashes = mano_pkl_mean(mano_root)
        if hashes != architecture['mano_hashes']:
            raise ValueError('MANO asset hashes differ from the checkpoint')
        self.register_buffer('mean_local', torch.as_tensor(mean, dtype=torch.float32))
        self.mano_layer = ManoCameraLayer(mano_root, fix_left_shapedirs=True)
        self.vae = load_wan_vae(backbone, video_config)
        self.register_buffer('rgb_mean', torch.as_tensor(RGB_MEAN.copy())[None, :, None, None])
        self.register_buffer('rgb_std', torch.as_tensor(RGB_STD.copy())[None, :, None, None])
        self.device = device

        ort.preload_dlls()
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.intra_op_num_threads = 2
        provider = [('CUDAExecutionProvider', {'device_id': str(device.index or 0), 'use_tf32': '0',
                                              'arena_extend_strategy': 'kSameAsRequested'})]
        self.encoder = ort.InferenceSession(str(paths['encoder']), options, providers=provider)
        self.heads = ort.InferenceSession(str(paths['heads']), options, providers=provider)
        if any(session.get_providers()[0] != 'CUDAExecutionProvider' for session in (self.encoder, self.heads)):
            raise RuntimeError('ONNX CUDA provider failed to initialize')

        self.frozen = {}
        with safe_open(backbone / 'diffusion_pytorch_model.safetensors', framework='pt', device='cpu') as source:
            for value in self.encoder.get_inputs():
                if value.name.startswith(WAN_PREFIX):
                    upstream = value.name.removeprefix(WAN_PREFIX).replace('.base_layer.', '.')
                    self.frozen[value.name] = source.get_tensor(upstream).to(device=device, dtype=torch.float32)

    def forward(self, batch):
        frame = batch['frame_valid'].bool()
        b, t, _, h, w = batch['rgb'].shape
        latent = torch.cat([encode_wan_clip(self.vae, clip, valid, self.rgb_mean, self.rgb_std)
                            for clip, valid in zip(batch['rgb'], frame, strict=True)]).float()
        features = run_graph(self.encoder, dict(latent=latent, frame_valid=frame), self.device, self.frozen)
        camera, calibrated, condition = select_camera(batch, PRESET)
        field = fixed_ray_field(camera)
        pixels = batch['image_pixel_valid'].bool()
        active = batch['depth_input_available'].bool() & frame
        valid = batch['depth_pixel_valid'].bool() & pixels & active[..., None, None]
        depth = batch['depth_m'].reshape(b*t, h, w).float()
        kind = torch.where(active, batch['depth_kind'], 0).flatten()
        xyz, valid = field.lift_depth(depth, valid.reshape(b*t, h, w), kind)
        inputs = dict(tokens=features['tokens'], frame_valid=frame, pixel_valid=pixels,
                      condition=condition, depth_active=active, xyz=xyz, depth_valid=valid)
        for level, size in enumerate(GRID_LEVELS):
            uv, rays, valid = field.grid_features(size)
            inputs.update({f'uv{level}': uv, f'rays{level}': rays, f'ray_valid{level}': valid})

        out = run_graph(self.heads, inputs, self.device)
        uv, ell = out['uv'], out['ell']
        delta = rotation_6d_to_matrix(out['six'], convention=COLUMNS_6D)
        roots = delta[..., 0, :, :]
        virtual = decode_virtual(field, uv[..., 9, :].reshape(b*t, 2, 2), ell.reshape(b*t, 2),
                                 roots.reshape(b*t, 2, 3, 3), FOCAL)
        anchor, root, distance, range_valid = guard_mcp_range(virtual, camera.model, frame, out['presence'], roots)
        rotations = torch.cat((root[..., None, :, :], self.mean_local @ delta[..., 1:, :, :]), -3)
        shape = out['shape'][:, None].expand(-1, t, -1, -1)
        vertices, joints, wrist = place_middle_mcp(self.mano_layer, rotations, shape, anchor)
        return dict(joints_camera=joints, vertices_camera=vertices, mano_rotation_matrices=rotations,
                    mano_rotations_6d=matrix_to_rotation_6d(rotations, convention=COLUMNS_6D),
                    mano_shape=shape, middle_mcp_translation=anchor, wrist_root_translation=wrist,
                    mcp_range_m=distance, mcp_range_valid=range_valid, virtual_log_distance=ell,
                    direct_uv_px=uv, presence_logit=out['presence'], heatmap_logits=out['heatmap_logits'],
                    heatmap_grid_hw=GRID_LEVELS[0], presence_output_valid=frame[..., None].expand(b, t, 2),
                    camera_calibration_known=calibrated, camera_condition_available=condition,
                    depth_input_available_effective=out['depth_effective'], **camera_metadata(camera, b, t))
