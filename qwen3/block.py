import torch
import torch.nn as nn
from qwen3.attention import GroupedQueryAttention
from qwen3.feedforward import FeedForward
from qwen3.norm import RMSNorm

class TransformerBlock(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.att = GroupedQueryAttention(
                d_in=cfg["emb_dim"],
                num_heads=cfg["n_heads"],
                num_kv_groups=cfg["n_kv_groups"],
                head_dim=cfg["head_dim"],
                qk_norm=cfg["qk_norm"],
                dtype=cfg["dtype"]
        )
        self.ff = FeedForward(cfg)
        self.norm1 = RMSNorm(cfg["emb_dim"])
        self.norm2 = RMSNorm(cfg["emb_dim"])

    def forward(self, x, mask, cos, sin, start_pos=0, kv_cache=None, layer_idx=None):
        shortcut = x
        x = self.norm1(x)
        x = self.att(
            x,
            mask,
            cos,
            sin,
            start_pos=start_pos,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
        )
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = x + shortcut

        return x 

