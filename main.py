import torch
from safetensors.torch import load_file
from qwen3.model import Qwen3Model
from qwen3.weights import load_weights_into_qwen

QWEN3_CONFIG_06_B = {
    "vocab_size": 151_936,
    "context_length": 40_960,
    "emb_dim": 1024,
    "n_heads": 16,
    "n_layers": 28,
    "hidden_dim": 3072,
    "head_dim": 128,
    "qk_norm": True,
    "n_kv_groups": 8,
    "rope_base": 1_000_000.0,
    "dtype": torch.bfloat16,
}

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)

model = Qwen3Model(QWEN3_CONFIG_06_B)
weights_dict = load_file("Qwen3-0.6B/model.safetensors")
load_weights_into_qwen(model, QWEN3_CONFIG_06_B, weights_dict)
del weights_dict  # free raw checkpoint RAM

model.to(device)
print(f"All Qwen3-0.6B weights loaded cleanly onto {device}!")
