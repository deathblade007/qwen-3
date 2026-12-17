from huggingface_hub import hf_hub_download

REPO_ID = "Qwen/Qwen3-0.6B"
LOCAL_DIR = "Qwen3-0.6B"

weights_file = hf_hub_download(
    repo_id=REPO_ID,
    filename="model.safetensors",
    local_dir=LOCAL_DIR,
)

tokenizer_file = hf_hub_download(
    repo_id=REPO_ID,
    filename="tokenizer.json",
    local_dir=LOCAL_DIR,
)

print("Weights saved to:  ", weights_file)
print("Tokenizer saved to:", tokenizer_file)
