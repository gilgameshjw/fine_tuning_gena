# lib/generate.py
import torch
import torch.nn.functional as F
from typing import Optional

@torch.inference_mode()
def generate(
    model,
    inputs: torch.LongTensor,
    max_new_tokens: int = 50,
    do_sample: bool = True,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eos_token_id: Optional[int] = None,
    early_stopping: bool = True,
) -> torch.LongTensor:
    """
    Generate text using a TorchScript language model.
    Mimics Hugging Face's `generate()` API.
    """
    if eos_token_id is None:
        raise ValueError("eos_token_id must be provided.")

    generated = inputs.clone()

    for _ in range(max_new_tokens):
        logits = model(generated)
        next_token_logits = logits[:, -1, :] / temperature

        if do_sample:
            probs = F.softmax(next_token_logits, dim=-1)
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)

            sorted_indices_to_remove = cumsum_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False

            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            mask = torch.zeros_like(next_token_logits, dtype=torch.bool)
            mask.scatter_(-1, indices_to_remove.unsqueeze(0), True)
            next_token_logits.masked_fill_(mask, float('-inf'))

            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

        if early_stopping and (next_token.item() == eos_token_id):
            break

        generated = torch.cat([generated, next_token], dim=1)

    return generated


def generate_text(model, tokenizer, prompt: str, max_new_tokens: int = 100, **gen_kwargs):
    """
    High-level text generation from a string prompt.
    """
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    outputs = generate(
        model=model,
        inputs=inputs,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        **gen_kwargs
    )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return " ".join(text.split())  # Clean whitespace
