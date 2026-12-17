import torch
from qwen3.kv_cache import KVCache

def sample_next_token(
    logits,
    temperature=0.0,
    top_k=None,
    top_p=None,
    seen_mask=None,
    presence_penalty=0.0,
):
    logits = logits.float()

    if presence_penalty > 0.0 and seen_mask is not None:
        logits = logits - seen_mask.float() * presence_penalty

    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k is not None and top_k > 0:
        top_k = min(top_k, logits.size(-1))
        top_vals, _ = torch.topk(logits, top_k, dim=-1)
        min_top_val = top_vals[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < min_top_val, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        sorted_mask = cumulative_probs > top_p
        sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
        sorted_mask[:, 0] = False

        sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
        logits = torch.full_like(logits, float("-inf"))
        logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def generate_text_stream(
    model,
    token_ids,
    max_new_tokens,
    eos_token_id=None,
    temperature=0.0,
    top_k=None,
    top_p=None,
    presence_penalty=0.0,
):
    model.eval()
    context_size = model.cfg["context_length"]
    kv_cache = KVCache(n_layers=model.cfg["n_layers"])
    seen_mask = torch.zeros(
        (token_ids.size(0), model.cfg["vocab_size"]),
        dtype=torch.bool,
        device=token_ids.device,
    )

    current_input = token_ids[:, -context_size:]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            if kv_cache.seq_len() >= context_size:
                break

            logits = model(current_input, kv_cache=kv_cache)
            logits = logits[:, -1, :]

            next_token = sample_next_token(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seen_mask=seen_mask,
                presence_penalty=presence_penalty,
            )

            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break

            seen_mask.scatter_(dim=1, index=next_token, value=True)
            yield next_token
            current_input = next_token
