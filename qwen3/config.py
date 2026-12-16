import torch

TOY_CONFIG = {
    "vocab_size": 100,
    "context_length": 16,
    "emb_dim": 4,
    "n_heads": 4,
    "n_layers": 2,
    "hidden_dim": 6,
    "head_dim": 2,
    "qk_norm": True,
    "n_kv_groups": 2,
    "rope_base": 10_000.0,
    "dtype": torch.float32,
}
