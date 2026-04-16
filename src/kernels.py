from __future__ import annotations

import torch

from .utils import to_torch_float


_VALID_KERNELS = {"linear", "rbf", "poly", "polynomial"}


def compute_kernel(
    X,
    Z=None,
    *,
    kernel: str = "rbf",
    gamma: float | None = None,
    degree: int = 3,
    coef0: float = 1.0,
    device: str = "cpu",
) -> torch.Tensor:
    """Compute a kernel matrix of shape (n_samples_X, n_samples_Z)."""
    if kernel not in _VALID_KERNELS:
        raise ValueError(f"Unknown kernel '{kernel}'. Valid options: {_VALID_KERNELS}.")

    X_t = to_torch_float(X, device=device)
    Z_t = X_t if Z is None else to_torch_float(Z, device=device)
    if X_t.ndim != 2 or Z_t.ndim != 2:
        raise ValueError("X and Z must both be 2D arrays/tensors.")
    if X_t.shape[1] != Z_t.shape[1]:
        raise ValueError("X and Z must have the same feature dimension.")

    if kernel == "linear":
        return X_t @ Z_t.T

    if kernel in {"poly", "polynomial"}:
        return (X_t @ Z_t.T + coef0) ** degree

    if gamma is None:
        gamma = 1.0 / X_t.shape[1]
    sq_dist = torch.cdist(X_t, Z_t, p=2) ** 2
    return torch.exp(-gamma * sq_dist)


# Compatibility alias.
computeK = compute_kernel
