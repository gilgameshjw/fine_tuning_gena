#!/usr/bin/env python
# script_fine_tuning_gena_1.py

import os
import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from lib.dataset import load_texts_from_dir, ChunkedTaleDataset
from lib.model_loader import load_torchscript_model_and_tokenizer

def train_model(model, dataloader, tokenizer, config):
    device = config['training']['device']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'])

    for epoch in tqdm(range(config['training']['num_epochs']), desc="Epochs"):
        total_loss = 0.0
        model.train()
        for batch in dataloader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)

            # Forward: TorchScript model returns logits directly
            logits = model(input_ids)

            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()

            loss = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=tokenizer.pad_token_id
            )

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1}/{config['training']['num_epochs']} | Avg Loss: {avg_loss:.4f}")

    return model


def main():
    # Load config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Load texts
    print("[1/4] Loading dataset...")
    texts = load_texts_from_dir(config['dataset']['data_dir'])
    print(f"✅ Loaded {len(texts)} text files.")

    # Load TorchScript model and tokenizer
    print("[2/4] Loading TorchScript model and tokenizer...")
    model, tokenizer, seq_len, device = load_torchscript_model_and_tokenizer(config)
    print(f"✅ Model loaded from {config['model']['local_model_dir']} on {device}.")

    # Create dataset
    print("[3/4] Creating chunked dataset...")
    dataset = ChunkedTaleDataset(texts, tokenizer, max_length=seq_len)
    dataloader = DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True
    )
    print(f"✅ Created {len(dataset)} chunks of length {seq_len}.")

    # Train
    print("[4/4] Starting fine-tuning...")
    model = train_model(model, dataloader, tokenizer, config)

    # Save fine-tuned TorchScript model
    save_dir = config['output']['save_dir']
    os.makedirs(save_dir, exist_ok=True)

    # Trace and save
    example = torch.randint(0, tokenizer.vocab_size, (1, seq_len // 2), device=device)
    traced_model = torch.jit.trace(model.eval(), example)
    traced_model.save(os.path.join(save_dir, "vwm_factorized_finetuned.pt"))

    # Save tokenizer for inference
    tokenizer.save_pretrained(save_dir)
    print(f"✅ Fine-tuned TorchScript model saved to {save_dir}")

    # Optional: Generate sample
    try:
        from lib.generate import generate_text
        print("\n✨ Generating sample tale...")
        sample = generate_text(
            model, tokenizer,
            prompt="Once upon a time",
            max_new_tokens=150,
            do_sample=True,
            temperature=0.9,
            top_p=0.9
        )
        print("=" * 60)
        print(sample)
        print("=" * 60)
    except Exception as e:
        print(f"⚠️ Generation skipped: {e}")


if __name__ == "__main__":
    main()