import torch
import torch.nn as nn

def compute_rope_params(head_dim , theta_base = 10000 , context_length = 4096 , dtype = torch.float32):
    assert head_dim % 2 == 0, "Embedding dimension must be even"
    inv_freq = 1.0 / (theta_base ** (torch.arange(0,head_dim,2,dtype=dtype)[: (head_dim // 2)].float() / head_dim))
    positions = torch.arange(context_length,dtype=dtype) 
    angles = positions.unsqueeze(1) * inv_freq.unsqueeze(0)
    angles = torch.cat([angles , angles] , dim=1)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    return cos , sin

def apply_rope(x , cos , sin , start_pos = 0):
    batch_size , num_heads , seq_len , head_dim = x.shape
    assert head_dim % 2 == 0, "Embedding dimension must be even"
    x1 = x[..., : head_dim // 2]  
    x2 = x[..., head_dim // 2 :]  

    cos = cos[start_pos : start_pos + seq_len , :].unsqueeze(0).unsqueeze(0)  
    sin = sin[start_pos:start_pos+seq_len, :].unsqueeze(0).unsqueeze(0)
    rotated = torch.cat((-x2 , x1) , dim=-1)
    x_rotated = (x * cos) + (rotated * sin)
    return x_rotated.to(dtype=x.dtype)
