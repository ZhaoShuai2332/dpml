"""Simple-composition privacy accountant for multi-round federated learning.

Given:
  * R         : number of communication rounds (each round = one DP release).
  * epsilon_total / delta_total: the total privacy budget the user wants to
    spend across all R rounds.

The simple composition theorem (Dwork & Roth, 2014, Theorem 3.16) states that
the composition of R mechanisms with privacy parameters (ε_i, δ_i) is
(Σ ε_i, Σ δ_i)-DP. We allocate the budget uniformly:

    epsilon_round = epsilon_total / R
    delta_round   = delta_total   / R

The accountant also tracks how much budget has been spent so far so that we
can plot it round-by-round.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional


def per_round_budget(epsilon_total: float, rounds: int,
                     delta_total: Optional[float] = None
                     ) -> Dict[str, Optional[float]]:
    """Convert a total budget into a per-round budget under simple composition."""
    if rounds <= 0:
        raise ValueError("rounds must be a positive integer")
    if epsilon_total <= 0:
        raise ValueError("epsilon_total must be positive")
    eps_round = epsilon_total / rounds
    delta_round = None
    if delta_total is not None:
        if not (0 < delta_total < 1):
            raise ValueError("delta_total must lie in (0, 1)")
        delta_round = delta_total / rounds
    return {"epsilon_round": eps_round, "delta_round": delta_round}


def cumulative_budget(epsilon_round: float, delta_round: Optional[float],
                      round_index_1_based: int) -> Dict[str, float]:
    """Total (ε, δ) consumed after `round_index_1_based` rounds."""
    if round_index_1_based < 0:
        raise ValueError("round index must be >= 0")
    return {
        "epsilon_spent": epsilon_round * round_index_1_based,
        "delta_spent": (delta_round or 0.0) * round_index_1_based,
    }


@dataclass
class SimpleComposition:
    """Stateful helper used by `scripts/train_dpfl.py`.

    Attributes
    ----------
    epsilon_total, delta_total : the *target* budget for the whole experiment.
    rounds                     : total number of communication rounds.
    mechanism                  : "laplace" / "gaussian" / "none".

    `spent` returns the cumulative (epsilon, delta) after `t` rounds.
    """

    epsilon_total: float
    rounds: int
    mechanism: str
    delta_total: Optional[float] = None
    _t: int = 0

    def __post_init__(self) -> None:
        if self.mechanism not in {"laplace", "gaussian", "none"}:
            raise ValueError(f"Unknown mechanism: {self.mechanism!r}")
        if self.mechanism == "none":
            # No DP: budget is infinite. We still maintain the round counter.
            self._per = {"epsilon_round": float("inf"), "delta_round": 0.0}
        else:
            self._per = per_round_budget(
                self.epsilon_total, self.rounds,
                self.delta_total if self.mechanism == "gaussian" else None,
            )
            if self._per["delta_round"] is None:
                # laplace -> pure eps-DP, delta is identically 0
                self._per["delta_round"] = 0.0

    @property
    def epsilon_round(self) -> float:
        return float(self._per["epsilon_round"])

    @property
    def delta_round(self) -> float:
        return float(self._per["delta_round"] or 0.0)

    def step(self) -> Dict[str, float]:
        """Advance one round and return the *cumulative* budget so far."""
        self._t += 1
        if self.mechanism == "none":
            return {"epsilon_spent": float("inf"), "delta_spent": 0.0,
                    "round": self._t}
        return {
            "epsilon_spent": self.epsilon_round * self._t,
            "delta_spent": self.delta_round * self._t,
            "round": self._t,
        }

    def report(self) -> Dict[str, float]:
        """Final composition report (for `privacy_report.json`)."""
        return {
            "mechanism": self.mechanism,
            "rounds": self.rounds,
            "epsilon_total_target": self.epsilon_total,
            "delta_total_target": self.delta_total if self.delta_total is not None else 0.0,
            "epsilon_round": self.epsilon_round,
            "delta_round": self.delta_round,
        }


__all__ = ["per_round_budget", "cumulative_budget", "SimpleComposition"]
