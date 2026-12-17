import torch


class KVCache:
    def __init__(self, n_layers: int):
        self.cache: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_layers

    def update(self, layer_idx: int, k_new: torch.Tensor, v_new: torch.Tensor):
        cached = self.cache[layer_idx]
        if cached is None:
            self.cache[layer_idx] = (k_new, v_new)
        else:
            k_prev, v_prev = cached
            k_cat = torch.cat((k_prev, k_new), dim=2)
            v_cat = torch.cat((v_prev, v_new), dim=2)
            self.cache[layer_idx] = (k_cat, v_cat)
        return self.cache[layer_idx]

    def seq_len(self) -> int:
        first = self.cache[0]
        if first is None:
            return 0
        return first[0].shape[2]

    def reset(self):
        self.cache = [None] * len(self.cache)

