"""Spatial attention and depth encoding for the MiroHand decoder."""

import torch
from torch import nn
from torch.nn import functional as F


class TypeExpert(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn_norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn_in = nn.Linear(dim, 4 * dim)
        self.ffn_out = nn.Linear(4 * dim, dim)

    def finish(self, tokens: torch.Tensor, attention: torch.Tensor) -> torch.Tensor:
        tokens = tokens + self.o(attention)
        return tokens + self.ffn_out(F.gelu(self.ffn_in(self.ffn_norm(tokens))))


class RaySpatialBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.hand, self.rgb, self.camera, self.depth = (TypeExpert(dim) for _ in range(4))

    def forward(self, hand, rgb, camera, camera_valid, depth, depth_valid, rgb_valid):
        parts = [(hand, self.hand), (rgb, self.rgb), (camera, self.camera)]
        masks = [torch.ones(hand.shape[:2], device=hand.device, dtype=torch.bool), rgb_valid, camera_valid]
        if self.depth is not None:
            parts.append((depth, self.depth)); masks.append(depth_valid)
        normalized = [expert.attn_norm(x) for x, expert in parts]
        q, k, v = [torch.cat([getattr(expert, name)(x) for x, (_, expert) in zip(normalized, parts)], 1)
                   for name in ("q", "k", "v")]
        n, count, dim = q.shape
        def heads(x):
            return x.reshape(n, count, self.heads, dim // self.heads).transpose(1, 2)
        attended = F.scaled_dot_product_attention(heads(q), heads(k), heads(v),
                                                   attn_mask=torch.cat(masks, 1)[:, None, None])
        attended = attended.transpose(1, 2).reshape(n, count, dim)
        chunks = attended.split([x.shape[1] for x, _ in parts], 1)
        output = [torch.where(mask[..., None], expert.finish(x, delta), 0)
                  for (x, expert), delta, mask in zip(parts, chunks, masks)]
        return (*output[:3], output[3] if self.depth is not None else depth)


class RayDepthEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(8, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, dim, 1))
        self.norm = nn.LayerNorm(dim)

    def forward(self, camera, depth, valid, kind, grid_hw):
        # Lift every valid depth pixel BEFORE pooling; don't multiply mean depth by a center ray.
        xyz, valid = camera.lift_depth(depth, valid, kind)
        support = F.adaptive_avg_pool2d(valid[:, None].float(), grid_hw)
        def mean(x):
            return F.adaptive_avg_pool2d(x * valid[:, None], grid_hw) / support.clamp_min(1e-6)
        distance = xyz.norm(dim=-1)[:, None]
        mean_xyz, mean_range = mean(xyz.permute(0, 3, 1, 2)), mean(distance)
        variance = (mean(distance.square()) - mean_range.square()).clamp_min(0)
        # Epsilon inside sqrt keeps backward finite at constant-depth patches.
        std = (variance + 1e-10).sqrt()
        local = F.avg_pool2d(mean_range * support, 3, 1, 1) / F.avg_pool2d(support, 3, 1, 1).clamp_min(1e-6)
        feature = torch.cat((mean_xyz, mean_range.clamp_min(1e-4).log(), mean_range-local,
                             std, support, (support > 0).float()), 1)
        feature = torch.where(support > 0, feature, 0)
        mask = support.flatten(1) > 0
        tokens = self.norm(self.spatial(feature).flatten(2).transpose(1, 2))
        return torch.where(mask[..., None], tokens, 0), mask, feature
