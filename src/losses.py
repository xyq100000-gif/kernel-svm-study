from __future__ import annotations

import torch


def _reduce(values: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "none":
        return values
    if reduction == "sum":
        return values.sum()
    if reduction == "mean":
        return values.mean()
    raise ValueError(f"Unknown reduction '{reduction}'.")



def hinge_loss(scores: torch.Tensor, y_true: torch.Tensor, reduction: str = "sum") -> torch.Tensor:
    y_true = y_true.view(-1)
    scores = scores.view(-1)
    losses = torch.clamp(1.0 - y_true * scores, min=0.0)
    return _reduce(losses, reduction)



def squared_hinge_loss(scores: torch.Tensor, y_true: torch.Tensor, reduction: str = "sum") -> torch.Tensor:
    y_true = y_true.view(-1)
    scores = scores.view(-1)
    losses = torch.clamp(1.0 - y_true * scores, min=0.0) ** 2
    return _reduce(losses, reduction)
