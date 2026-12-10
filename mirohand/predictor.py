"""Load the release checkpoint and predict camera-space hands from T8 clips."""

import json
from pathlib import Path

import numpy as np
import torch

from .bundle import DEFAULT_BUNDLE, bootstrap, sha256
from .preprocessing import prepare_clip


INPUT_KEYS = ('rgb', 'frame_valid', 'K', 'K_calibration_valid',
              'camera_condition_available', 'depth_input_available', 'depth_m',
              'depth_pixel_valid', 'depth_kind', 'image_pixel_valid')
CAMERA_KEYS = ('geometry_camera_K', 'geometry_camera_valid', 'geometry_camera_model',
               'geometry_camera_distortion', 'geometry_camera_max_angle')
OUTPUT_KEYS = ('joints_camera', 'vertices_camera', 'mano_rotation_matrices',
               'mano_rotations_6d', 'mano_shape', 'middle_mcp_translation',
               'wrist_root_translation', 'mcp_range_m', 'mcp_range_valid',
               'virtual_log_distance', 'direct_uv_px',
               'presence_logit', 'presence_output_valid', 'geometry_camera_K',
               'geometry_camera_model', 'geometry_camera_distortion', 'geometry_camera_max_angle',
               'camera_calibration_known', 'camera_condition_available',
               'depth_input_available_effective')


def is_task_weight(name):
    return name != '_extra_state' and not name.startswith(
        ('encoder.vae.', 'mano_layer.')
    ) and (not name.startswith('encoder.vision.dit.') or 'lora_' in name
           or name.startswith('encoder.vision.dit.patch_embedding.')
    )


class MiroHandInference:
    def __init__(self, bundle=None, checkpoint=None, *, backbone=None, mano_root=None,
                 device='cuda:0', verify=True):
        self.bundle = bootstrap(bundle or DEFAULT_BUNDLE)
        self.manifest = json.loads((self.bundle / 'manifest.json').read_text())
        self.calibration = json.loads((self.bundle / 'presence_calibration.json').read_text())
        explicit_checkpoint = checkpoint is not None
        checkpoint = Path(checkpoint) if explicit_checkpoint else self.bundle / 'weights' / self.manifest['checkpoint_filename']
        backbone = Path(backbone) if backbone else self.bundle / 'weights' / 'Wan2.2-Fun-5B-Control'
        mano_root = Path(mano_root) if mano_root else self.bundle / 'assets' / 'mano'
        onnx_release = self.manifest.get('onnx')
        onnx_spec = None
        if onnx_release and not explicit_checkpoint:
            onnx_spec = onnx_release['variants'][onnx_release['default']]
            checkpoint = checkpoint.parent / onnx_spec['encoder']
        elif checkpoint.suffix == '.onnx':
            variants = onnx_release['variants'].values() if onnx_release else ()
            onnx_spec = next((spec for spec in variants if spec['encoder'] == checkpoint.name), None)
            if onnx_spec is None:
                raise ValueError(f'Unknown MiroHand ONNX encoder: {checkpoint.name}')
        if verify:
            files = self.manifest['backbone']['files']
            if onnx_spec:
                expected_assets = [(checkpoint.parent / name, digest) for name, digest in onnx_spec['files'].items()]
            else:
                expected_assets = [(checkpoint, self.manifest['checkpoint_sha256']),
                                   (self.bundle/'caption.safetensors', self.manifest['caption_sha256'])]
            expected_assets.extend((backbone/item['filename'], item['sha256']) for item in files)
            for path, expected in expected_assets:
                if sha256(path) != expected:
                    raise ValueError(f'SHA256 mismatch for {path}')
        self.device = torch.device(device)
        if self.device.type != 'cuda':
            raise ValueError('MiroHand requires a CUDA GPU with BF16 support')
        with torch.cuda.device(self.device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError('MiroHand requires a CUDA GPU with BF16 support')
        torch.backends.cuda.matmul.allow_tf32 = True
        if onnx_spec:
            from .modeling.onnx_runtime import OnnxMiroHand

            paths = {role: checkpoint.parent / onnx_spec[role] for role in ('encoder', 'heads')}
            video_config = self.bundle / 'mirohand/modeling/configs/wan_civitai_5b.yaml'
            model = OnnxMiroHand(paths, backbone, video_config, mano_root, self.manifest['architecture'], self.device)
            self.model = model.requires_grad_(False).to(self.device).eval()
            if 'calibration' in onnx_spec:
                self.calibration = onnx_spec['calibration']
            self.onnx_spec = onnx_spec
            self.use_bf16 = False
            self.precision = 'onnx-fp32'
            return
        from safetensors.torch import load_file
        from .modeling.model import MiroHandModel

        video_config = self.bundle / 'mirohand/modeling/configs/wan_civitai_5b.yaml'

        model = MiroHandModel(dict(weights=str(backbone), video_config=str(video_config),
                              caption=str(self.bundle/'caption.safetensors')), mano_root=mano_root)
        if model.get_extra_state() != self.manifest['architecture']:
            raise ValueError('Model architecture or MANO files differ from the checkpoint')
        task = load_file(str(checkpoint), device='cpu')
        expected = {name for name in model.state_dict() if is_task_weight(name)}
        if set(task) != expected:
            raise ValueError('Checkpoint tensor names do not match the model')
        missing, unexpected = model.load_state_dict(task, strict=False)
        if unexpected or set(missing) != set(model.state_dict()) - expected:
            raise ValueError('Checkpoint parameter mapping differs')
        self.model = model.requires_grad_(False).to(self.device).eval()
        self.onnx_spec = None
        self.use_bf16 = True
        self.precision = 'bf16'

    @torch.inference_mode()
    def predict_prepared(self, arrays, *, mode='full', include_heatmaps=False, presence_threshold=None):
        """Accept model inputs as unbatched T8 arrays, with no GT fields."""
        if not set(INPUT_KEYS).issubset(arrays):
            raise ValueError('Missing prepared input fields: ' + str(set(INPUT_KEYS) - set(arrays)))
        has_camera_model = any(k in arrays for k in CAMERA_KEYS)
        keys = INPUT_KEYS + CAMERA_KEYS if has_camera_model else INPUT_KEYS
        if not set(keys).issubset(arrays):
            raise ValueError('Incomplete native camera fields')
        inputs = {k: torch.as_tensor(arrays[k], device=self.device).unsqueeze(0) for k in keys}
        if inputs['rgb'].shape != (1, 8, 3, 512, 896) or not inputs['frame_valid'].any():
            raise ValueError('Expected normalized [8,3,512,896] RGB and at least one valid frame')
        frame = inputs['frame_valid'].bool()
        known = inputs['K_calibration_valid'].bool() & frame
        if mode == 'auto':
            mode = 'full'
        if mode not in ('full', 'rgb', 'rgb_k', 'rgb_k_depth'):
            raise ValueError('Invalid feature mode')
        if presence_threshold is None:
            if mode not in self.calibration['modes']:
                raise ValueError('This mode has no independent calibration; provide presence_threshold for a labeled diagnostic')
            threshold = float(self.calibration['modes'][mode]['threshold'])
            threshold_policy = self.calibration['modes'][mode]['policy']
        else:
            threshold = float(presence_threshold)
            if not np.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError('presence_threshold must be finite and between zero and one')
            threshold_policy = 'user_override'
        # Match each mode's calibrated feature provider exactly.
        inputs['camera_condition_available'] = known if mode != 'rgb' else torch.zeros_like(frame)
        inputs['depth_input_available'] = inputs['depth_input_available'].bool() & frame & (mode in ('full', 'rgb_k_depth'))
        if mode == 'rgb_k_depth' and not inputs['depth_input_available'].any():
            raise ValueError('rgb_k_depth requires available depth')
        if mode in ('rgb_k', 'rgb_k_depth') and not known[frame].all():
            raise ValueError('Camera-conditioned modes require real K on all valid frames')
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            prediction = self.model(inputs)
        from .geometry.rotations import matrix_to_axis_angle
        result = {k: prediction[k][0].detach().cpu().numpy() for k in OUTPUT_KEYS}
        result['mano_pose_axis_angle'] = matrix_to_axis_angle(prediction['mano_rotation_matrices'].float())[0].cpu().numpy().reshape(8, 2, 48)
        score = prediction['presence_logit'].sigmoid()[0].cpu().numpy()
        result['presence_score'] = score
        result['display_keep'] = (score >= threshold) & result['presence_output_valid']
        result['frame_valid'] = frame[0].cpu().numpy()
        if include_heatmaps:
            result['heatmap_logits'] = prediction['heatmap_logits'][0].float().cpu().numpy()
        from .modeling.depth_guard import DEFAULT_MCP_RANGE_M, DONOR_PRESENCE_THRESHOLD, MAX_MCP_RANGE_M
        weights = self.onnx_spec or self.manifest
        provenance = dict(feature_mode=mode, precision=self.precision,
            checkpoint_sha256=weights['checkpoint_sha256'],
            feature_provider=self.calibration['feature_provider'], presence_threshold=threshold,
            presence_threshold_policy=threshold_policy, calibration_scope=self.calibration['scope'],
            presence_filter=True, geometry_presence_filtered=False,
            units='meters', hand_order=['left', 'right'], temporal='offline_bidirectional_T8',
            mcp_range_guard=dict(max_m=MAX_MCP_RANGE_M, default_m=DEFAULT_MCP_RANGE_M,
                                 donor_presence_threshold=DONOR_PRESENCE_THRESHOLD,
                                 fallback='nearest_valid_same_hand_in_window'))
        if self.onnx_spec:
            provenance['onnx_files_sha256'] = self.onnx_spec['files']
        return result, provenance

    def predict_clip(self, rgb, K=None, *, depth_mm=None, depth_m=None,
                     distortion=None, camera_model='pinhole', max_angle=None, mode='full',
                     include_heatmaps=False, presence_threshold=None):
        arrays, preprocessing = prepare_clip(self.bundle, rgb, K, depth_mm=depth_mm,
            depth_m=depth_m, distortion=distortion, camera_model=camera_model,
            max_angle=max_angle, mode=mode)
        result, provenance = self.predict_prepared(arrays, mode=preprocessing['mode'],
            include_heatmaps=include_heatmaps, presence_threshold=presence_threshold)
        result = {k: v[:len(rgb)] for k, v in result.items()}
        provenance['preprocessing'] = preprocessing
        return result, provenance
