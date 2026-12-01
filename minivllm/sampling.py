"""Pick the next token for every row of a batch, each row with its own settings."""

from __future__ import annotations

import torch


def sample(logits: torch.Tensor, temperatures: list[float], top_ps: list[float]) -> list[int]:
    """logits: [B, vocab] float32. Greedy where temperature == 0, otherwise temperature + top-p."""
    greedy = logits.argmax(dim=-1)
    if all(t == 0 for t in temperatures):
        return greedy.tolist()

    device = logits.device
    temps = torch.tensor([t if t > 0 else 1.0 for t in temperatures], device=device)
    probs = torch.softmax(logits / temps[:, None], dim=-1)

    # Top-p (nucleus): keep the smallest set of tokens whose probabilities sum to top_p.
    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
    cumulative = sorted_probs.cumsum(dim=-1)
    top_p = torch.tensor(top_ps, device=device)[:, None]
    sorted_probs[(cumulative - sorted_probs) > top_p] = 0.0
    choice = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
    sampled = sorted_idx.gather(-1, choice[:, None]).squeeze(-1)

    is_greedy = torch.tensor([t == 0 for t in temperatures], device=device)
    return torch.where(is_greedy, greedy, sampled).tolist()
