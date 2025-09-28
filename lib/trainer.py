# lib/trainer.py
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

def train_model(model, dataloader, tokenizer, config):
    """
    Standard training loop for causal language modeling.
    """
    device = config['training']['device']
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'])

    for epoch in tqdm(range(config['training']['num_epochs']), desc="Epochs"):
        total_loss = 0.0
        model.train()

        for batch in dataloader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(device)

            logits = model(input_ids)

            # Shift for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = input_ids[..., 1:].contiguous()

            loss = F.cross_entropy(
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
