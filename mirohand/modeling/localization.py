"""Patch heatmaps and sub-patch offsets for fixed left and right joint slots."""

from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F


def decode_heatmap_offset(logits, offsets, grid_hw, image_hw):
    gh, gw = grid_hw
    h, w = image_hw
    if logits.shape[-1] != gh*gw or offsets.shape != (*logits.shape, 2):
        raise ValueError("Heatmap/offset grid mismatch")
    y, x = torch.meshgrid(torch.arange(gh, device=logits.device), torch.arange(gw, device=logits.device), indexing="ij")
    cells = torch.stack((x, y), -1).reshape(-1, 2).to(logits.dtype)
    index = logits.argmax(-1)
    selection = F.one_hot(index, gh*gw).to(logits.dtype)
    positions = (cells+.5+offsets)*logits.new_tensor((w/gw, h/gh))-.5
    return (selection[..., None]*positions).sum(-2), index


class HeatmapOffsetHead(nn.Module):
    def __init__(self, dim, *, fp32_logits=False):
        super().__init__()
        self.fp32_logits = fp32_logits
        self.query = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64))
        self.key = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 64))
        self.offset_query = nn.Linear(dim, 16)
        self.offset_key = nn.Linear(dim, 16)
        self.offset_out = nn.Linear(16, 2)
        nn.init.zeros_(self.offset_out.weight)
        nn.init.zeros_(self.offset_out.bias)

    def forward(self, joint_tokens, memory, memory_valid, grid_hw, image_hw):
        b, t, hands, joints, dim = joint_tokens.shape
        queries = joint_tokens.reshape(b*t, hands*joints, dim)
        query, key = self.query(queries).float(), self.key(memory).float()
        # .float() alone does not prevent AMP from casting this matmul to BF16.
        precision = torch.autocast(device_type=query.device.type, enabled=False) if self.fp32_logits else nullcontext()
        with precision:
            logits = query @ key.transpose(-1, -2)/8
        logits = logits.masked_fill(~memory_valid[:, None], -1e4)
        pair = self.offset_query(queries)[:, :, None] + self.offset_key(memory)[:, None]
        offsets = self.offset_out(F.gelu(pair)).float()
        uv, index = decode_heatmap_offset(logits, offsets, grid_hw, image_hw)
        return {"uv": uv.reshape(b, t, hands, joints, 2),
                "heatmap_logits": logits.reshape(b, t, hands, joints, -1),
                "offsets": offsets.reshape(b, t, hands, joints, -1, 2),
                "cell_index": index.reshape(b, t, hands, joints)}
