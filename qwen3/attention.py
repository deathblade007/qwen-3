import torch
import torch.nn as nn 
from qwen3.norm import RMSNorm
from qwen3.rope import apply_rope

class GroupedQueryAttention(nn.Module):
    def __init__(self,d_in,num_heads,num_kv_groups,head_dim = None,qk_norm = False,dtype = None):
        super().__init__()
        assert num_heads % num_kv_groups == 0, "num_heads must be divisible by num_kv_groups"
        self.num_heads = num_heads
        self.num_kv_groups = num_kv_groups
        self.group_size = num_heads // num_kv_groups

        if head_dim is None:
            assert d_in % num_heads == 0 , "`d_in` must be divisible by `num_heads` if `head_dim` is not set"
            head_dim = d_in // num_heads

        self.head_dim = head_dim
        self.d_out = num_heads * head_dim

        self.W_query = nn.Linear(d_in , self.d_out , bias=False,dtype=dtype)
        self.W_key = nn.Linear(d_in , num_kv_groups * head_dim , bias=False,dtype=dtype)
        self.W_value = nn.Linear(d_in , num_kv_groups * head_dim , bias=False,dtype=dtype)
        self.out_proj = nn.Linear(self.d_out , d_in , bias=False , dtype=dtype)

        if qk_norm:
            self.q_norm = RMSNorm(head_dim)
            self.k_norm = RMSNorm(head_dim)
        else:
            self.q_norm = self.k_norm = None
        
    def forward(self,x,mask,cos,sin,start_pos = 0 , kv_cache = None , layer_idx = None):
        b , num_tokens , _ = x.shape

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        queries = queries.view(b,num_tokens,self.num_heads , self.head_dim)
        keys = keys.view(b,num_tokens , self.num_kv_groups , self.head_dim)
        values = values.view(b,num_tokens , self.num_kv_groups , self.head_dim)

        queries = queries.transpose(1,2)
        keys = keys.transpose(1,2)
        values = values.transpose(1,2)

        if self.q_norm:
            queries = self.q_norm(queries)
        if self.k_norm:
            keys = self.k_norm(keys)

        queries = apply_rope(queries,cos,sin,start_pos)
        keys = apply_rope(keys,cos,sin,start_pos)

        if kv_cache is not None and layer_idx is not None:
            keys , values = kv_cache.update(layer_idx,keys , values)

        keys = keys.repeat_interleave(self.group_size, dim=1)
        values = values.repeat_interleave(self.group_size, dim=1)

        attn_scores = queries @ keys.transpose(2,3)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask,-torch.inf)

        attn_weights = torch.softmax(attn_scores / self.head_dim ** 0.5 , dim=-1)

        context = (attn_weights @ values).transpose(1,2).reshape(b,num_tokens,self.d_out)
        return self.out_proj(context)
























