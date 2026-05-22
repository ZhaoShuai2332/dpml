"""FedAvg server: owns the global model, aggregates client updates."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from ..utils import model_to_vector, vector_to_model


class Server:
    """Stateful holder of the global model.

    Aggregation rule (FedAvg with server learning rate):

        Δ̄  = (1 / m) * Σ_k Δ_k         # average over participating clients
        θ_{t+1} = θ_t + server_lr * Δ̄

    With server_lr = 1.0 this reduces to the original FedAvg formula.
    """

    def __init__(self, model: nn.Module, server_lr: float = 1.0,
                 device: torch.device | None = None) -> None:
        self.model = model
        self.server_lr = float(server_lr)
        self.device = device or torch.device("cpu")
        self.model.to(self.device)

    # -- parameter snapshots ------------------------------------------------
    @torch.no_grad()
    def global_vec(self) -> torch.Tensor:
        """Flat copy of the current global parameters."""
        return model_to_vector(self.model).to(self.device)

    @torch.no_grad()
    def set_from_vec(self, vec: torch.Tensor) -> None:
        vector_to_model(vec.to(self.device), self.model)

    # -- aggregation --------------------------------------------------------
    @torch.no_grad()
    def aggregate(self, updates: List[torch.Tensor]) -> torch.Tensor:
        """Mean of (DP-noised) client updates, applied to the global model.

        Returns the new flat parameter vector.
        """
        if not updates:
            raise ValueError("No client updates received.")
        stacked = torch.stack(updates, dim=0)            # [m, P]
        mean_delta = stacked.mean(dim=0)                 # [P]
        new_vec = self.global_vec() + self.server_lr * mean_delta
        self.set_from_vec(new_vec)
        return new_vec


__all__ = ["Server"]
