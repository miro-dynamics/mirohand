"""Load the Wan VAE and encode normalized RGB clips."""

import torch


def load_wan_vae(backbone_dir, video_config):
    from . import videox_wan
    from omegaconf import OmegaConf
    from videox_fun.models.wan_vae3_8 import AutoencoderKLWan3_8

    config_vae = OmegaConf.load(video_config)['vae_kwargs']
    return AutoencoderKLWan3_8.from_pretrained(
        str(backbone_dir / config_vae.get('vae_subpath', 'Wan2.2_VAE.pth')),
        additional_kwargs=OmegaConf.to_container(config_vae),
    ).to(torch.bfloat16).requires_grad_(False).eval()


@torch.no_grad()
def encode_wan_clip(vae, clip, valid, rgb_mean, rgb_std):
    frames = len(clip)
    padded = 1 + ((frames - 1 + 3) // 4) * 4
    ids = torch.arange(padded, device=clip.device).clamp_max(frames-1)
    real = torch.arange(frames, device=clip.device)
    previous = torch.where(valid, real, -1).cummax(0).values
    first = torch.where(valid, real, frames).amin()
    pixels = clip[previous[ids].clamp_min(first)]
    pixels = ((pixels.float()*rgb_std+rgb_mean).clamp(0,1)*2-1)
    encoded = vae.encode(pixels.permute(1,0,2,3).unsqueeze(0).to(torch.bfloat16))
    distribution = encoded[0] if isinstance(encoded, (tuple, list)) else encoded.latent_dist
    return distribution.mode().to(torch.bfloat16)
