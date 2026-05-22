"""Loss functions used by the GRNN gradient-inversion attack.

Notation
--------
`grad_observed` : tuple of per-parameter gradient tensors that the attacker
  has observed (e.g. the DP-noised model update divided by -lr).
`grad_hat`      : the same structure, but produced by differentiating
  loss(model(x_hat), y_hat) w.r.t. model.parameters().

Both tuples must contain tensors with identical shapes and orderings.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F


def _flatten(grads: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in grads])


def cosine_grad_loss(grad_hat: Sequence[torch.Tensor],
                     grad_obs: Sequence[torch.Tensor]) -> torch.Tensor:
    """1 − cos(grad_hat, grad_obs) on the concatenated parameter axis.

    Cosine matching (Geiping et al., 2020) is *scale-invariant*, which is what
    we want when the observed gradient was scaled by the learning rate or
    clipped — the direction is the privacy-leaking part, not the magnitude.
    """
    a = _flatten(grad_hat)
    b = _flatten(grad_obs)
    return 1.0 - F.cosine_similarity(a, b, dim=0, eps=1e-8)


def mse_grad_loss(grad_hat: Sequence[torch.Tensor],
                  grad_obs: Sequence[torch.Tensor]) -> torch.Tensor:
    """Sum of L2 distances between matched gradient tensors."""
    return sum(((gh - go) ** 2).sum() for gh, go in zip(grad_hat, grad_obs))


def total_variation(img: torch.Tensor) -> torch.Tensor:
    """Anisotropic TV regulariser used to keep reconstructed images smooth.

    `img` has shape [B, C, H, W]. Returned scalar = TV summed over the batch.
    """
    dh = (img[:, :, 1:, :] - img[:, :, :-1, :]).abs().mean()
    dw = (img[:, :, :, 1:] - img[:, :, :, :-1]).abs().mean()
    return dh + dw


def label_entropy(soft_label: torch.Tensor) -> torch.Tensor:
    """Entropy of a soft label distribution. Smaller => more confident."""
    p = soft_label.clamp_min(1e-8)
    return -(p * p.log()).sum(dim=1).mean()


__all__ = [
    "cosine_grad_loss",
    "mse_grad_loss",
    "total_variation",
    "label_entropy",
]
