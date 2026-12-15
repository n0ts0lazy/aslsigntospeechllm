"""Batched spatial attention for the fixed 224 x 224 Qwen vision grid."""
from types import MethodType

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb_vision


def _spatial_attention(self, hidden_states, cu_seqlens, position_embeddings,
                       max_seqlen=None, **kwargs):
    # One independent 14 x 14 spatial grid per temporal pair. Never attend across grids.
    width = 14 * 14
    groups = cu_seqlens.numel() - 1
    if self.training or hidden_states.size(0) != groups * width:
        raise ValueError('Expected frozen vision and the 224-square cache profile')
    q, k, v = self.qkv(hidden_states).view(-1, 3, self.num_heads, self.head_dim).unbind(1)
    q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)

    def batch(t):
        return t.reshape(groups, width, self.num_heads, self.head_dim).transpose(1, 2)

    out = torch.nn.functional.scaled_dot_product_attention(
        batch(q), batch(k), batch(v), scale=self.scaling, dropout_p=0., is_causal=False)
    return self.proj(out.transpose(1, 2).reshape(hidden_states.shape))


def batch_spatial_attention(model):
    if model.training or model.patch_size != 16 or model.spatial_merge_size != 2:
        raise ValueError('Unexpected vision configuration')
    for block in model.blocks:
        block.attn.forward = MethodType(_spatial_attention, block.attn)
