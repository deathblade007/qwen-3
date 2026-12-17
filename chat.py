import re
import sys
import time
import torch
from safetensors.torch import load_file

from qwen3.model import Qwen3Model
from qwen3.weights import load_weights_into_qwen
from qwen3.tokenizer import Qwen3Tokenizer
from qwen3.generate import generate_text_stream

# ANSI terminal colors
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"

REPO_ID = "Qwen/Qwen3-0.6B"
WEIGHTS_PATH = "Qwen3-0.6B/model.safetensors"
TOKENIZER_PATH = "Qwen3-0.6B/tokenizer.json"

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


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model_and_tokenizer(device):
    print(f"{DIM}Loading Qwen3-0.6B onto {device}...{RESET}", flush=True)
    t0 = time.perf_counter()

    tokenizer = Qwen3Tokenizer(
        tokenizer_file_path=TOKENIZER_PATH,
        repo_id=REPO_ID,
        apply_chat_template=False,  # chat.py builds the multi-turn prompt directly
    )
    cfg = dict(QWEN3_CONFIG_06_B)
    if device.type == "cpu":
        cfg["dtype"] = torch.float32
    elif device.type == "cuda" and not torch.cuda.is_bf16_supported():
        cfg["dtype"] = torch.float16

    model = Qwen3Model(cfg)
    weights_dict = load_file(WEIGHTS_PATH)
    load_weights_into_qwen(model, cfg, weights_dict)
    del weights_dict

    model.to(device)
    model.eval()

    print(f"{DIM}Ready in {time.perf_counter() - t0:.1f}s.{RESET}\n")
    return model, tokenizer


def strip_thinking(text):
    """Remove <think>...</think> blocks before saving assistant replies to history."""
    cleaned = re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL)
    return cleaned.strip()


def format_conversation(history, add_thinking):
    """Format full multi-turn history into Qwen3's ChatML structure."""
    prompt = ""
    for msg in history:
        prompt += f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n"
    prompt += "<|im_start|>assistant\n"
    if not add_thinking:
        prompt += "<think>\n\n</think>\n\n"
    return prompt


def print_banner(thinking_mode, max_new_tokens):
    mode = "ON" if thinking_mode else "OFF"
    print(f"{BOLD}Qwen3-0.6B Terminal Chat{RESET}")
    print(
        f"{DIM}Commands: /think (toggle reasoning: {mode}) | "
        f"/clear (reset chat) | /max <n> (limit: {max_new_tokens}) | /exit{RESET}"
    )
    print(f"{DIM}Press Ctrl+C mid-reply to stop generation.{RESET}\n")


def main():
    device = get_device()
    model, tokenizer = load_model_and_tokenizer(device)

    history = []
    thinking_mode = False
    max_new_tokens = 512

    print_banner(thinking_mode, max_new_tokens)

    while True:
        try:
            user_input = input(f"{CYAN}{BOLD}You > {RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{DIM}Bye.{RESET}")
            break

        if not user_input:
            continue

        # Slash commands
        if user_input in ("/exit", "/quit"):
            print(f"{DIM}Bye.{RESET}")
            break
        if user_input == "/clear":
            history.clear()
            print(f"{YELLOW}Conversation cleared.{RESET}\n")
            continue
        if user_input == "/think":
            thinking_mode = not thinking_mode
            state = "ON" if thinking_mode else "OFF"
            print(f"{YELLOW}Thinking mode: {state}{RESET}\n")
            continue
        if user_input.startswith("/max "):
            parts = user_input.split(maxsplit=1)
            if parts[1].isdigit() and int(parts[1]) > 0:
                max_new_tokens = int(parts[1])
                print(f"{YELLOW}Max new tokens set to {max_new_tokens}.{RESET}\n")
            else:
                print(f"{YELLOW}Usage: /max 512{RESET}\n")
            continue

        # Append user turn and encode full conversation
        history.append({"role": "user", "content": user_input})
        prompt = format_conversation(history, add_thinking=thinking_mode)
        input_ids = torch.tensor(
            [tokenizer.encode(prompt, chat_wrapped=False)],
            dtype=torch.long,
            device=device,
        )

        print(f"{GREEN}{BOLD}Qwen3 > {RESET}", end="", flush=True)

        generated_ids = []
        printed_len = 0
        t_start = time.perf_counter()

        try:
            for next_token in generate_text_stream(
                model=model,
                token_ids=input_ids,
                max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                temperature=0.6 if thinking_mode else 0.7,
                top_k=20,
                top_p=0.95 if thinking_mode else 0.8,
                presence_penalty=1.5,
            ):
                generated_ids.append(next_token.item())

                decoded = tokenizer.decode(generated_ids)

                # Wait if a multi-byte UTF-8 character is split across BPE tokens
                if decoded.endswith("\ufffd"):
                    continue

                chunk = decoded[printed_len:]
                printed_len = len(decoded)

                if "<think>" in chunk:
                    chunk = chunk.replace("<think>", f"{DIM}<think>")
                if "</think>" in chunk:
                    chunk = chunk.replace("</think>", f"</think>{RESET}")

                print(chunk, end="", flush=True)

        except KeyboardInterrupt:
            print(f"{RESET} {YELLOW}[stopped]{RESET}", end="")
        finally:
            print(RESET)

        elapsed = time.perf_counter() - t_start
        tok_count = len(generated_ids)
        tps = tok_count / elapsed if elapsed > 0 else 0.0
        print(f"{DIM}[{tok_count} tokens | {tps:.1f} tok/s]{RESET}\n")

        # Save only the final reply (strip <think> blocks) to keep history clean
        full_reply = tokenizer.decode(generated_ids)
        clean_reply = strip_thinking(full_reply)
        if clean_reply:
            history.append({"role": "assistant", "content": clean_reply})
        else:
            # Drop dangling user turn if generation was stopped before any final answer
            history.pop()


if __name__ == "__main__":
    main()
