"""FedAvg client: receives global parameters, runs local SGD, returns a
flattened *model update* vector Δ = θ_local − θ_global ready for DP.

We intentionally return the update rather than the full local parameters so
that:
  1. the DP mechanism can operate directly on Δ (which is what's released to
     the server);
  2. the server-side aggregation cleanly composes into a single GD-style step
     `θ_{t+1} = θ_t + server_lr * mean(Δ_k)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..utils import model_to_vector, vector_to_model


@dataclass
class LocalUpdateConfig:
    """Configuration for one client's local optimisation."""

    epochs: int = 1
    batch_size: int = 64
    lr: float = 0.05
    optimizer: str = "sgd"   # "sgd" | "adam"
    momentum: float = 0.9
    weight_decay: float = 0.0


def _make_optimizer(params: Iterable[torch.nn.Parameter],
                    cfg: LocalUpdateConfig) -> torch.optim.Optimizer:
    if cfg.optimizer.lower() == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum,
                               weight_decay=cfg.weight_decay)
    if cfg.optimizer.lower() == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"Unknown optimizer: {cfg.optimizer!r}")


def local_train(
    model: nn.Module,
    loader: DataLoader,
    cfg: LocalUpdateConfig,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Run `cfg.epochs` passes of SGD on `loader`. Returns (Δ_vector, stats).

    The model is modified in place (callers should pass a *copy* of the global
    parameters before calling, or restore them afterwards).
    """
    model.train()
    optimizer = _make_optimizer(model.parameters(), cfg)

    theta_before = model_to_vector(model).to(device)

    num_seen = 0
    loss_sum = 0.0
    for _ in range(int(cfg.epochs)):
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()

            loss_sum += float(loss.detach().item()) * xb.size(0)
            num_seen += xb.size(0)

    theta_after = model_to_vector(model).to(device)
    delta = theta_after - theta_before

    stats = {
        "num_samples": num_seen,
        "avg_loss": loss_sum / max(num_seen, 1),
    }
    return delta, stats


class Client:
    """Thin convenience wrapper bundling a client_id + dataloader + cfg.

    The model itself is *not* owned by the client (we instantiate one shared
    model on the server side and re-use it for each client to save memory).
    """

    def __init__(self, client_id: int, loader: DataLoader,
                 cfg: LocalUpdateConfig) -> None:
        self.client_id = client_id
        self.loader = loader
        self.cfg = cfg

    def __len__(self) -> int:
        return len(self.loader.dataset)

    def compute_update(self, model: nn.Module, global_vec: torch.Tensor,
                       device: torch.device) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Reset `model` to `global_vec`, run local training, return Δ + stats."""
        vector_to_model(global_vec, model)
        delta, stats = local_train(model, self.loader, self.cfg, device)
        stats["client_id"] = self.client_id
        return delta, stats


__all__ = ["LocalUpdateConfig", "local_train", "Client"]
