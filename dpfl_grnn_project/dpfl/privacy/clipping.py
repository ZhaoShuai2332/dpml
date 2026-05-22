"""Vector clipping primitives.

`clip_l1` and `clip_l2` rescale a tensor in-place so that its L1 / L2 norm is
at most `max_norm`. If the norm is already small enough, the tensor is left
untouched. They both return the *scaling factor* actually applied so that the
caller can log it and use it inside sensitivity calculations if desired.
"""

from __future__ import annotations

import torch


def l1_norm(x: torch.Tensor) -> torch.Tensor:
    """Return ||x||_1 as a scalar tensor."""
    return x.abs().sum()


def l2_norm(x: torch.Tensor) -> torch.Tensor:
    """Return ||x||_2 as a scalar tensor."""
    return x.norm(p=2)


def clip_l1(x: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Return x rescaled so that ||x||_1 <= max_norm. Out-of-place."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    n = l1_norm(x)
    factor = torch.clamp(max_norm / (n + 1e-12), max=1.0)
    return x * factor


def clip_l2(x: torch.Tensor, max_norm: float) -> torch.Tensor:
    """Return x rescaled so that ||x||_2 <= max_norm. Out-of-place."""
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    n = l2_norm(x)
    factor = torch.clamp(max_norm / (n + 1e-12), max=1.0)
    return x * factor


__all__ = ["l1_norm", "l2_norm", "clip_l1", "clip_l2"]
