from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import torch


ArrayLike = np.ndarray | torch.Tensor | Iterable[float]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_numpy(x: ArrayLike) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def to_torch_float(x: ArrayLike, device: str = "cpu") -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().to(device=device, dtype=torch.float32)
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def ensure_pm1(y: ArrayLike) -> np.ndarray:
    """Normalize binary labels to {-1, +1}.

    Accepts labels already encoded as {-1, +1} or {0, 1}. Singleton label
    arrays such as [1, 1, 1] or [-1, -1] are also accepted, which matters for
    edge cases during model selection when a weak model predicts a single class.
    """
    y_np = to_numpy(y).reshape(-1)
    unique = set(np.unique(y_np).tolist())
    if unique.issubset({-1, 1}):
        return np.where(y_np >= 0, 1, -1).astype(np.int64)
    if unique.issubset({0, 1}):
        return np.where(y_np > 0, 1, -1).astype(np.int64)
    raise ValueError(f"Expected binary labels in {{-1, +1}} or {{0, 1}}, got {sorted(unique)}.")
