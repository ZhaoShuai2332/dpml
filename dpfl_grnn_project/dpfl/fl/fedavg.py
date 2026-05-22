"""One full FedAvg round + a standalone evaluator.

The round consists of:

  1. Server samples `clients_per_round` clients uniformly without replacement.
  2. Every sampled client downloads the current global parameters, runs
     `local_epochs` of SGD on its private data, and computes Δ_k.
  3. The client clips Δ_k and adds DP noise (Laplace or Gaussian).
  4. The server averages the (noised) Δ_k and updates the global model.

The DP noise is added *before* the update leaves the client, so the server
(which we treat as the attacker in the GRNN experiments) only ever sees the
already-protected update.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..privacy import apply_mechanism
from .client import Client
from .server import Server


def run_round(
    server: Server,
    clients: Sequence[Client],
    clients_per_round: int,
    rng: np.random.Generator,
    device: torch.device,
    *,
    dp_mechanism: str = "none",
    clip_norm: float = 1.0,
    epsilon_round: Optional[float] = None,
    delta_round: Optional[float] = None,
    torch_generator: Optional[torch.Generator] = None,
) -> Dict[str, float]:
    """Execute one FedAvg communication round with optional client-side DP.

    Returns a stats dict (avg local loss, mean pre/post clip norm, noise scale).
    """
    if clients_per_round > len(clients):
        raise ValueError("clients_per_round exceeds available clients")

    selected_ids = rng.choice(len(clients), size=clients_per_round, replace=False)
    global_vec = server.global_vec()

    noised_updates: List[torch.Tensor] = []
    loss_accum = 0.0
    pre_norms: List[float] = []
    post_norms: List[float] = []
    noise_scales: List[float] = []

    for cid in selected_ids:
        client = clients[int(cid)]
        delta, stats = client.compute_update(server.model, global_vec, device)
        loss_accum += stats["avg_loss"]

        noised, info = apply_mechanism(
            delta,
            mechanism=dp_mechanism,
            clip_norm=clip_norm,
            epsilon_round=epsilon_round,
            delta_round=delta_round,
            generator=torch_generator,
        )
        pre_norms.append(info.pre_clip_norm)
        post_norms.append(info.post_clip_norm)
        noise_scales.append(info.noise_scale)
        noised_updates.append(noised)

    server.aggregate(noised_updates)

    return {
        "selected_clients": [int(x) for x in selected_ids],
        "avg_local_loss": loss_accum / clients_per_round,
        "mean_pre_clip_norm": float(np.mean(pre_norms)),
        "mean_post_clip_norm": float(np.mean(post_norms)),
        "noise_scale": float(noise_scales[0]) if noise_scales else 0.0,
    }


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             device: torch.device) -> Tuple[float, float]:
    """Return (test_loss, test_accuracy) over `loader`."""
    model.eval()
    total = 0
    correct = 0
    loss_sum = 0.0
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        loss = F.cross_entropy(logits, yb, reduction="sum")
        loss_sum += float(loss.item())
        preds = logits.argmax(dim=1)
        correct += int((preds == yb).sum().item())
        total += yb.size(0)
    return loss_sum / total, correct / total


__all__ = ["run_round", "evaluate"]
