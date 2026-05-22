"""Pure-scalar noise-scale formulas for the Laplace and Gaussian mechanisms.

These helpers are kept in a separate module from ``mechanisms.py`` so that
they can be imported without a torch dependency. ``mechanisms.py`` re-exports
the same names for backwards compatibility.

Replace-one neighbouring relation, so for clipping bound C:
    sensitivity = 2 * C

Laplace:
    b = sensitivity / epsilon_round = 2 * C1 / epsilon_round

Gaussian (Dwork & Roth, 2014):
    sigma = sensitivity * sqrt(2 * ln(1.25 / delta_round)) / epsilon_round
"""

from __future__ import annotations

import math


def gaussian_sigma(epsilon_round: float, delta_round: float,
                   clip_norm: float) -> float:
    """Sigma for the classical Gaussian mechanism with sensitivity = 2 * C2."""
    if epsilon_round <= 0:
        raise ValueError("epsilon_round must be positive")
    if not (0 < delta_round < 1):
        raise ValueError("delta_round must lie in (0, 1)")
    sensitivity = 2.0 * float(clip_norm)
    return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta_round)) / epsilon_round


def laplace_scale(epsilon_round: float, clip_norm: float) -> float:
    """Scale b for the Laplace mechanism with sensitivity = 2 * C1."""
    if epsilon_round <= 0:
        raise ValueError("epsilon_round must be positive")
    sensitivity = 2.0 * float(clip_norm)
    return sensitivity / epsilon_round
