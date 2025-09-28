# lib/model_loader.py
import os
import torch
import json
from pathlib import Path
from huggingface_hub import hf_hub_download, login, whoami

def load_torchscript_model_and_tokenizer(config):
    """
    Load TorchScript model from local dir; download from HF Hub if missing (with auth).
    """
    local_dir = Path(config['model']['local_model_dir'])
    ts_filename = config['model']['torchscript_filename']
    ts_path = local_dir / ts_filename

    local_dir.mkdir(parents=True, exist_ok=True)

    # Resolve token: config > env var > None
    hf_token = config['model'].get('hf_token') or os.getenv('HF_TOKEN')

    # Authenticate if token is available
    if hf_token:
        try:
            whoami(token=hf_token)  # Verify token
            print("✅ Authenticated with Hugging Face Hub.")
        except Exception as e:
            print(f"⚠️ HF Token invalid or expired: {e}")
            hf_token = None
    else:
        print("ℹ️ No HF token provided. Attempting anonymous download (will fail for private repos).")

    # Download if missing
    if not ts_path.exists():
        print(f"⚠️ Model not found at {ts_path}. Downloading from Hugging Face Hub...")
        hf_repo_id = config['model']['hf_repo_id']

        try:
            # Download .pt file
            hf_hub_download(
                repo_id=hf_repo_id,
                filename=ts_filename,
                local_dir=local_dir,
                local_dir_use_symlinks=False,
                token=hf_token
            )
            # Download .meta.json
            meta_filename = ts_filename + ".meta.json"
            hf_hub_download(
                repo_id=hf_repo_id,
                filename=meta_filename,
                local_dir=local_dir,
                local_dir_use_symlinks=False,
                token=hf_token
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to download model from HF Hub. "
                f"Possible causes:\n"
                f"- Repo '{hf_repo_id}' does not exist\n"
                f"- Repo is private and token is missing/invalid\n"
                f"- File '{ts_filename}' not in repo\n"
                f"Error: {e}"
            )

    # Load metadata
    meta_path = ts_path.with_suffix(ts_path.suffix + ".meta.json")
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        print("⚠️ No metadata file. Using defaults.")
        meta = {"vocab_name": "gpt2", "seq_len": config['model']['seq_len']}

    # Load tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(meta["vocab_name"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    device = config['training']['device']
    model = torch.jit.load(str(ts_path), map_location=device)
    model.train()

    # Verify gradients
    test_input = torch.randint(0, tokenizer.vocab_size, (2, meta['seq_len']), device=device)
    with torch.enable_grad():
        logits = model(test_input)
        loss = logits.sum()
        loss.backward()
        if not any(p.grad is not None for p in model.parameters()):
            raise RuntimeError("Model does not support backpropagation!")

    seq_len = int(meta.get("seq_len", config['model']['seq_len']))
    return model, tokenizer, seq_len, device