from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from qwen3.kv_cache import KVCache
from qwen3.model import Qwen3Model
from qwen3.tokenizer import Qwen3Tokenizer
from qwen3.weights import load_weights_into_qwen


QWEN3_06B_CONFIG = {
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


def get_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def find_project_file(filename: str, search_root: Path) -> Path | None:
    direct = search_root / filename
    if direct.is_file():
        return direct

    ignored_dirs = {".git", ".venv", "venv", "__pycache__", ".mypy_cache"}
    for path in search_root.rglob(filename):
        if any(part in ignored_dirs for part in path.parts):
            continue
        if path.is_file():
            return path
    return None


def load_safetensors_weights(model_dir: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    single_file = model_dir / "model.safetensors"
    if single_file.is_file():
        return load_file(str(single_file))

    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    params: dict[str, torch.Tensor] = {}
    for shard in shards:
        params.update(load_file(str(shard)))
    return params


def resolve_model_dir(explicit_dir: str | None) -> Path | None:
    if explicit_dir:
        return Path(explicit_dir)

    root = Path.cwd()
    weight_file = find_project_file("model.safetensors", root)
    if weight_file is not None:
        return weight_file.parent

    for path in root.rglob("*.safetensors"):
        if ".git" not in path.parts and ".venv" not in path.parts:
            return path.parent
    return None


@torch.no_grad()
def generate_no_cache(
    model: Qwen3Model,
    token_ids: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[int], float]:
    """Greedy generation re-feeding the full sequence every step (no KV cache)."""
    context_size = model.cfg["context_length"]
    ids = token_ids.clone()
    generated: list[int] = []

    sync_device(device)
    t_start = time.perf_counter()

    for _ in range(max_new_tokens):
        idx_cond = ids[:, -context_size:]
        logits = model(idx_cond)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated.append(int(next_token.item()))
        ids = torch.cat((ids, next_token), dim=1)

    sync_device(device)
    elapsed = time.perf_counter() - t_start
    return generated, elapsed


@torch.no_grad()
def generate_with_cache(
    model: Qwen3Model,
    token_ids: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
) -> tuple[list[int], float, float]:
    """Greedy generation using KVCache (prefill once + 1-token decode steps)."""
    context_size = model.cfg["context_length"]
    kv_cache = KVCache(n_layers=model.cfg["n_layers"])
    current_input = token_ids[:, -context_size:]
    generated: list[int] = []

    sync_device(device)
    t_start = time.perf_counter()
    ttft = 0.0

    for step in range(max_new_tokens):
        if kv_cache.seq_len() >= context_size:
            break

        logits = model(current_input, kv_cache=kv_cache)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)

        if step == 0:
            sync_device(device)
            ttft = time.perf_counter() - t_start

        generated.append(int(next_token.item()))
        current_input = next_token

    sync_device(device)
    elapsed = time.perf_counter() - t_start
    return generated, elapsed, ttft


def build_prompt_ids(
    prompt: str,
    model_dir: Path | None,
    device: torch.device,
    fallback_len: int = 32,
) -> tuple[torch.Tensor, Qwen3Tokenizer | None]:
    tok_path: Path | None = None
    if model_dir is not None and (model_dir / "tokenizer.json").is_file():
        tok_path = model_dir / "tokenizer.json"
    else:
        tok_path = find_project_file("tokenizer.json", Path.cwd())

    if tok_path is not None:
        tokenizer = Qwen3Tokenizer(
            tokenizer_file_path=str(tok_path),
            repo_id="Qwen/Qwen3-0.6B",
            apply_chat_template=True,
            add_generation_prompt=True,
            add_thinking=False,
        )
        encoded = tokenizer.encode(prompt)
        return torch.tensor([encoded], dtype=torch.long, device=device), tokenizer

    # Fallback when no tokenizer.json is available
    ids = torch.randint(10, 1000, (1, fallback_len), dtype=torch.long, device=device)
    return ids, None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare Qwen3Model generation speed with and without KV cache."
    )
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[32, 64, 128, 256],
        help="List of output token lengths to benchmark (default: 32 64 128 256).",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Explain how a transformer model generates text step by step.",
        help="Prompt to encode for the benchmark.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=None,
        help="Directory containing model.safetensors and tokenizer.json (auto-detected if omitted).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["mps", "cuda", "cpu"],
        help="Device to run on (auto-detected if omitted).",
    )
    parser.add_argument(
        "--no-weights",
        action="store_true",
        help="Skip loading safetensors weights and benchmark with random weights.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="Warmup tokens to run before timing (default: 5).",
    )
    args = parser.parse_args()

    device = get_device(args.device)
    cfg = dict(QWEN3_06B_CONFIG)
    if device.type == "cpu":
        cfg["dtype"] = torch.float32
    elif device.type == "cuda" and not torch.cuda.is_bf16_supported():
        cfg["dtype"] = torch.float16

    model_dir = None if args.no_weights else resolve_model_dir(args.model_dir)

    print(f"Device       : {device} ({cfg['dtype']})")
    t_load = time.perf_counter()
    model = Qwen3Model(cfg)

    if not args.no_weights:
        if model_dir is None:
            print("Warning      : No .safetensors weights found. Running with random weights.")
            print("               Pass --model-dir /path/to/weights to load Qwen3-0.6B.")
        else:
            print(f"Weights dir  : {model_dir}")
            params = load_safetensors_weights(model_dir)
            load_weights_into_qwen(model, cfg, params)
            del params

    model.to(device)
    model.eval()
    sync_device(device)
    print(f"Model ready  : {time.perf_counter() - t_load:.2f}s")

    input_ids, tokenizer = build_prompt_ids(args.prompt, model_dir, device)
    print(f"Prompt tokens: {input_ids.shape[1]}")
    print(f"Warmup steps : {args.warmup} tokens (excluded from timing)\n")

    # Warmup both paths so MPS/CUDA kernel compilation does not skew the first run
    if args.warmup > 0:
        generate_no_cache(model, input_ids, args.warmup, device)
        generate_with_cache(model, input_ids, args.warmup, device)

    header = (
        f"{'New Tokens':>10} | "
        f"{'No Cache (s)':>12} | {'No Cache (tok/s)':>16} | "
        f"{'KV Cache (s)':>12} | {'KV Cache (tok/s)':>16} | "
        f"{'Decode (tok/s)':>14} | {'Speedup':>8} | {'Exact Match':>11}"
    )
    divider = "-" * len(header)
    print(header)
    print(divider)

    last_cached_tokens: list[int] = []

    for n_tokens in args.tokens:
        tokens_no_cache, time_no_cache = generate_no_cache(model, input_ids, n_tokens, device)
        tokens_cached, time_cached, ttft = generate_with_cache(model, input_ids, n_tokens, device)

        tps_no_cache = len(tokens_no_cache) / time_no_cache
        tps_cached = len(tokens_cached) / time_cached
        decode_time = max(time_cached - ttft, 1e-9)
        decode_tps = max(len(tokens_cached) - 1, 0) / decode_time
        speedup = time_no_cache / time_cached

        exact_match = tokens_no_cache == tokens_cached
        if exact_match:
            match_str = "YES"
        else:
            first_diff = next(
                (i for i, (a, b) in enumerate(zip(tokens_no_cache, tokens_cached)) if a != b),
                min(len(tokens_no_cache), len(tokens_cached)),
            )
            match_str = f"diff@{first_diff}"

        print(
            f"{n_tokens:>10} | "
            f"{time_no_cache:>12.2f} | {tps_no_cache:>16.2f} | "
            f"{time_cached:>12.2f} | {tps_cached:>16.2f} | "
            f"{decode_tps:>14.2f} | {speedup:>7.2f}x | {match_str:>11}"
        )
        last_cached_tokens = tokens_cached

    print(divider)
    print(
        "Note: Greedy decoding (temp=0.0) is used so both runs execute the exact same\n"
        "      token count without early EOS stopping. Minor bfloat16 rounding diffs\n"
        "      can occasionally appear after many tokens on MPS/GPU."
    )

    if tokenizer is not None and last_cached_tokens:
        preview = tokenizer.decode(last_cached_tokens[:40]).replace("\n", " ")
        print(f"\nSample output (first 40 tokens): {preview}...")


if __name__ == "__main__":
    main()
