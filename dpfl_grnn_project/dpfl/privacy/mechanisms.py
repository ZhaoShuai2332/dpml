"""Differential privacy mechanisms (manually implemented, no Opacus).

Notation
--------
* Clipping bound C controls per-client influence:
    - Laplace mechanism uses **L1 clipping** with bound C1.
    - Gaussian mechanism uses **L2 clipping** with bound C2.
* We use the **replace-one** neighbouring relation: replacing one client by
  another can change the per-client released update by at most 2*C, so we set
        sensitivity = 2 * C
  for both mechanisms.

Laplace mechanism (epsilon-DP)
------------------------------
    Δ' = clip_L1(Δ, C1)              (so ||Δ'||_1 <= C1)
    b  = sensitivity / epsilon_round
        = 2 * C1 / epsilon_round
    Δ_dp = Δ' + Lap(0, b)            (i.i.d. per coordinate)

Gaussian mechanism ((epsilon, delta)-DP, Dwork–Roth)
----------------------------------------------------
    Δ' = clip_L2(Δ, C2)              (so ||Δ'||_2 <= C2)
    σ  = sensitivity * sqrt(2 * ln(1.25 / delta_round)) / epsilon_round
        = 2 * C2 * sqrt(2 * ln(1.25 / delta_round)) / epsilon_round
    Δ_dp = Δ' + N(0, σ² I)

The dispatcher `apply_mechanism` performs clipping + noise and returns the
final (still flat) update vector together with a metadata dict that the
training loop can log.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .clipping import clip_l1, clip_l2, l1_norm, l2_norm

# The scalar noise-scale formulas live in a torch-free module so that the
# accountant unit tests can import them without pulling in the deep-learning
# stack. They are re-exported here for backwards compatibility.
from .noise_formulas import gaussian_sigma, laplace_scale


# -----------------------------------------------------------------------------
# Concrete mechanism implementations
# -----------------------------------------------------------------------------
@dataclass
class MechanismInfo:
    """Metadata about the mechanism applied to one update."""

    mechanism: str
    clip_norm: float
    noise_scale: float       # b (Laplace) or σ (Gaussian); 0 for 'none'
    epsilon_round: float
    delta_round: float
    pre_clip_norm: float     # ||Δ|| before clipping (L1 or L2)
    post_clip_norm: float    # ||Δ|| after clipping

    def to_dict(self) -> Dict[str, float]:
        return self.__dict__.copy()


def laplace_mechanism(
    delta: torch.Tensor,
    epsilon_round: float,
    clip_norm: float,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, MechanismInfo]:
    """Clip in L1 then add i.i.d. Laplace noise."""
    pre = float(l1_norm(delta).item())
    clipped = clip_l1(delta, clip_norm)
    post = float(l1_norm(clipped).item())
    b = laplace_scale(epsilon_round, clip_norm)

    # Laplace via inverse CDF: U ~ Uniform(-0.5, 0.5);  X = -b * sign(U) * ln(1 - 2|U|)
    u = torch.empty_like(clipped).uniform_(-0.5, 0.5, generator=generator)
    noise = -b * torch.sign(u) * torch.log1p(-2.0 * u.abs())
    out = clipped + noise

    info = MechanismInfo(
        mechanism="laplace",
        clip_norm=float(clip_norm),
        noise_scale=float(b),
        epsilon_round=float(epsilon_round),
        delta_round=0.0,
        pre_clip_norm=pre,
        post_clip_norm=post,
    )
    return out, info


def gaussian_mechanism(
    delta: torch.Tensor,
    epsilon_round: float,
    delta_round: float,
    clip_norm: float,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, MechanismInfo]:
    """Clip in L2 then add i.i.d. Gaussian noise."""
    pre = float(l2_norm(delta).item())
    clipped = clip_l2(delta, clip_norm)
    post = float(l2_norm(clipped).item())
    sigma = gaussian_sigma(epsilon_round, delta_round, clip_norm)

    noise = torch.empty_like(clipped).normal_(mean=0.0, std=sigma, generator=generator)
    out = clipped + noise

    info = MechanismInfo(
        mechanism="gaussian",
        clip_norm=float(clip_norm),
        noise_scale=float(sigma),
        epsilon_round=float(epsilon_round),
        delta_round=float(delta_round),
        pre_clip_norm=pre,
        post_clip_norm=post,
    )
    return out, info


def no_dp(delta: torch.Tensor, clip_norm: float = 0.0) -> Tuple[torch.Tensor, MechanismInfo]:
    """Pass-through. We still record the L2 norm for inspection."""
    pre = float(l2_norm(delta).item())
    info = MechanismInfo(
        mechanism="none",
        clip_norm=float(clip_norm),
        noise_scale=0.0,
        epsilon_round=float("inf"),
        delta_round=0.0,
        pre_clip_norm=pre,
        post_clip_norm=pre,
    )
    return delta, info


# -----------------------------------------------------------------------------
# Dispatcher
# -----------------------------------------------------------------------------
def apply_mechanism(
    delta: torch.Tensor,
    mechanism: str,
    clip_norm: float,
    epsilon_round: Optional[float] = None,
    delta_round: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, MechanismInfo]:
    """Apply the configured DP mechanism to an update vector.

    The caller is responsible for converting the model update into a flat
    tensor (see `dpfl.utils.model_to_vector` and the FedAvg server code).
    """
    m = mechanism.lower()
    if m == "none":
        return no_dp(delta, clip_norm=clip_norm)
    if m == "laplace":
        if epsilon_round is None:
            raise ValueError("epsilon_round required for laplace mechanism")
        return laplace_mechanism(delta, epsilon_round, clip_norm, generator=generator)
    if m == "gaussian":
        if epsilon_round is None or delta_round is None:
            raise ValueError("epsilon_round and delta_round required for gaussian mechanism")
        return gaussian_mechanism(delta, epsilon_round, delta_round, clip_norm,
                                   generator=generator)
    raise ValueError(f"Unknown mechanism: {mechanism!r}")


__all__ = [
    "MechanismInfo",
    "gaussian_sigma",
    "laplace_scale",
    "laplace_mechanism",
    "gaussian_mechanism",
    "no_dp",
    "apply_mechanism",
]
