import torch
import torch.nn as nn 
from qwen3.block import TransformerBlock
from qwen3.norm import RMSNorm
from qwen3.rope import compute_rope_params

class Qwen3Model(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"],cfg["emb_dim"],dtype=cfg["dtype"])
        self.trf_blocks = nn.ModuleList(
                [TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = RMSNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"],cfg["vocab_size"],bias=False,dtype=cfg["dtype"])

        if cfg["head_dim"] is None:
            head_dim = cfg["emb_dim"] // cfg["n_heads"]
        else:
            head_dim = cfg["head_dim"]

        cos, sin = compute_rope_params(
            head_dim=head_dim,
            theta_base=cfg["rope_base"],
            context_length=cfg["context_length"],
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.cfg = cfg

    def forward(self, in_idx, kv_cache=None):
        token_embeds = self.tok_emb(in_idx)
        x = token_embeds

        num_tokens = x.shape[1]
        start_pos = kv_cache.seq_len() if kv_cache is not None else 0

        if num_tokens > 1:
            total_len = start_pos + num_tokens
            mask = torch.triu(
                torch.ones(num_tokens, total_len, device=x.device, dtype=torch.bool),
                diagonal=start_pos + 1,
            )
        else:
            mask = None

        for layer_idx, block in enumerate(self.trf_blocks):
            x = block(
                x,
                mask,
                self.cos,
                self.sin,
                start_pos=start_pos,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
            )

        x = self.final_norm(x)
        logits = self.out_head(x.to(self.cfg["dtype"]))
        return logits 

