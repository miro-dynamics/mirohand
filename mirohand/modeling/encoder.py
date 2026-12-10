"""Clean-latent Wan feature extraction using ACE's public feature path."""
import json
from pathlib import Path
from typing import NamedTuple

import torch
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

# Load the pinned VideoX-Fun compatibility modules before importing ACE.
from . import videox_wan
from ace_ego_hand.archs.wan_backbone import WanBackbone, fold_tokens
from videox_fun.models.wan_transformer3d import Wan2_2Transformer3DModel

from ..preprocessing import RGB_MEAN, RGB_STD
from .wan_vae import encode_wan_clip, load_wan_vae


class PatchFeatures(NamedTuple):
    tokens: torch.Tensor
    grid_hw: tuple[int, int]
    patch_size: int


class AceFeatureBackbone(WanBackbone):
    """Use the official parameters for the prefix read by ACE's feature path."""

    def __init__(self, weights):
        nn.Module.__init__(self)
        config = json.loads((weights / 'config.json').read_text())
        self.num_layers = 16
        with init_empty_weights():
            self.dit = Wan2_2Transformer3DModel.from_config(
                config, num_layers=self.num_layers, add_ref_conv=False,
                in_channels=config['in_dim'], hidden_size=config['dim'],
            )
        self.dit.head = nn.Identity()
        with safe_open(weights / 'diffusion_pytorch_model.safetensors', framework='pt', device='cpu') as file:
            state = {name: file.get_tensor(name) for name in self.dit.state_dict()}
            self.dit.load_state_dict(state, strict=True, assign=True)
        self.dit.to(torch.bfloat16).requires_grad_(False).eval()
        self.compute_dtype = torch.bfloat16
        self.dim = self.dit.dim
        self.noisy_channels = 48
        self.control_channels = self.dit.in_dim - self.noisy_channels


class AceWanEncoder(nn.Module):
    def __init__(self, config, output_dim):
        super().__init__()
        model_dir = Path(config['weights'])
        video_config = config['video_config']
        self.vision = AceFeatureBackbone(model_dir)
        self.vision.dit.time_embedding.float()
        self.vision.dit.time_projection.float()
        self.vision.enable_training(lora_rank=64, lora_alpha=64, lora_dropout=0.,
                                    train_patch_embed=True, train_head=False)
        with torch.no_grad():
            for name, parameter in self.vision.dit.named_parameters():
                if 'lora_B' in name:
                    assert torch.count_nonzero(parameter) == 0, name
        targets = [p for n, p in self.vision.dit.named_parameters() if 'lora_' in n]
        assert sum(p.numel() for p in targets) == 85_983_232
        self.vae = load_wan_vae(model_dir, video_config)
        caption = load_file(config['caption'])['caption']
        self.register_buffer('caption', caption, persistent=False)
        self.register_buffer('rgb_mean', torch.as_tensor(RGB_MEAN.copy())[None,:,None,None], persistent=False)
        self.register_buffer('rgb_std', torch.as_tensor(RGB_STD.copy())[None,:,None,None], persistent=False)
        self.projection = nn.Sequential(nn.LayerNorm(self.vision.dim), nn.Linear(self.vision.dim, output_dim))

    def forward(self, rgb, frame_valid):
        batch, frames, _, height, width = rgb.shape
        if frames != 8 or height%32 or width%32 or not frame_valid.any(1).all():
            raise ValueError('Wan needs T8 clips with valid frames and dimensions divisible by 32')
        vids = torch.cat([encode_wan_clip(self.vae, clip, valid, self.rgb_mean, self.rgb_std)
                          for clip, valid in zip(rgb, frame_valid, strict=True)])
        control = vids.new_zeros(batch, self.vision.control_channels, *vids.shape[2:])
        caption = self.caption.to(vids.dtype)
        timestep = torch.zeros(batch, device=vids.device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            taps, _, grid = self.vision.forward_features(vids, control, [caption]*batch, timestep,
                                                          tap_layers=(15,), run_head=False)
        video = fold_tokens(taps[15], grid).permute(0,2,1,3,4).float().contiguous()
        real = torch.arange(frames, device=vids.device)
        low = real//4
        high = (low+1).clamp_max(video.shape[1]-1)
        alpha = (real%4).float().view(1,-1,1,1,1)/4
        video = video[:,low].lerp(video[:,high], alpha).flatten(0,1)
        spatial = (height//16, width//16)
        video = F.interpolate(video, size=spatial, mode='bilinear', align_corners=False)
        tokens = self.projection(video.flatten(2).transpose(1,2))
        return PatchFeatures(tokens.masked_fill(~frame_valid.flatten()[:,None,None],0), spatial, 16)
