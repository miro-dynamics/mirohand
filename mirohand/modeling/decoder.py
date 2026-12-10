"""Temporal attention for the MiroHand decoder."""

import torch
from torch import nn


class TemporalUpdate(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        use_temporal: bool,
        use_bimanual: bool,
        position_mode: str = "none",
        relative_bias_max_distance: int = 15,
        attention_mode: str = "bidirectional",
    ) -> None:
        super().__init__()
        if position_mode not in {"none", "relative_bias"}:
            raise ValueError(f"Unknown temporal position mode: {position_mode}")
        if position_mode != "none" and not use_temporal:
            raise ValueError("temporal position conditioning requires use_temporal=True")
        if relative_bias_max_distance < 1:
            raise ValueError("relative_bias_max_distance must be positive")
        if attention_mode not in {"bidirectional", "causal"}:
            raise ValueError(f"Unknown temporal attention mode: {attention_mode}")
        self.use_temporal = use_temporal
        self.use_bimanual = use_bimanual
        self.position_mode = position_mode
        self.heads = heads
        self.relative_bias_max_distance = relative_bias_max_distance
        self.attention_mode = attention_mode
        if use_temporal:
            self.temporal_norm = nn.LayerNorm(dim)
            self.temporal_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
            if position_mode == "relative_bias":
                self.relative_position_bias = nn.Parameter(
                    torch.zeros(heads, 2 * relative_bias_max_distance + 1)
                )
        if use_bimanual:
            self.bimanual_norm = nn.LayerNorm(dim)
            self.bimanual_attention = nn.MultiheadAttention(dim, heads, batch_first=True)

    def _relative_attention_bias(
        self, batch_hands: int, time: int, dtype: torch.dtype, device: torch.device,
    ) -> torch.Tensor | None:
        if self.position_mode == "none":
            return None
        positions = torch.arange(time, device=device)
        # Signed key-query displacement preserves ordered offline-video direction.
        relative = positions[None, :] - positions[:, None]
        relative = relative.clamp(
            -self.relative_bias_max_distance, self.relative_bias_max_distance,
        ) + self.relative_bias_max_distance
        per_head = self.relative_position_bias[:, relative].to(dtype=dtype)
        return per_head[None].expand(batch_hands, -1, -1, -1).reshape(
            batch_hands * self.heads, time, time,
        )

    def _attention_mask(
        self, batch_hands: int, time: int, dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor | None:
        attention_mask = self._relative_attention_bias(
            batch_hands, time, dtype, device,
        )
        if self.attention_mode == "bidirectional":
            return attention_mask
        future = torch.triu(
            torch.ones(time, time, dtype=torch.bool, device=device), diagonal=1,
        )
        if attention_mask is None:
            return future
        return attention_mask.masked_fill(future[None], float("-inf"))

    def forward(self, tokens: torch.Tensor, frame_valid: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch, time, hands, dim = tokens.shape
        aux: dict[str, torch.Tensor] = {}
        if self.use_temporal:
            per_hand = tokens.permute(0, 2, 1, 3).reshape(batch * hands, time, dim)
            normalized = self.temporal_norm(per_hand)
            key_padding = (~frame_valid)[:, None].expand(batch, hands, time).reshape(batch * hands, time)
            attention_mask = self._attention_mask(
                batch * hands, time, normalized.dtype, normalized.device,
            )
            if attention_mask is not None and attention_mask.dtype != torch.bool:
                float_padding = torch.zeros_like(key_padding, dtype=normalized.dtype)
                key_padding_mask: torch.Tensor = float_padding.masked_fill(key_padding, float("-inf"))
            else:
                key_padding_mask = key_padding
            delta, weights = self.temporal_attention(
                normalized, normalized, normalized,
                key_padding_mask=key_padding_mask, attn_mask=attention_mask,
                need_weights=True,
            )
            per_hand = per_hand + delta
            tokens = per_hand.reshape(batch, hands, time, dim).permute(0, 2, 1, 3)
            aux["temporal_attention"] = weights.reshape(batch, hands, time, time)
            aux["temporal_update_norm"] = torch.linalg.vector_norm(delta, dim=-1).reshape(batch, hands, time).permute(0, 2, 1)
        if self.use_bimanual:
            pairs = tokens.reshape(batch * time, hands, dim)
            normalized = self.bimanual_norm(pairs)
            delta, weights = self.bimanual_attention(normalized, normalized, normalized, need_weights=True)
            tokens = (pairs + delta).reshape(batch, time, hands, dim)
            aux["bimanual_attention"] = weights.reshape(batch, time, hands, hands)
        return tokens * frame_valid[:, :, None, None].to(tokens.dtype), aux
