"""GRNN-style gradient inversion attack on a single MNIST sample.

Threat model
------------
The attacker is the honest-but-curious server, which observes:
  * the global model parameters θ at the start of the round (white-box);
  * one client's released update Δ (clipped + DP-noised when DP is enabled).

Because we use one local step of plain SGD with learning rate `lr`, the
released update is approximately
    Δ ≈ - lr * ∇_θ L(θ; x, y) + DP_noise.
We therefore reconstruct (x, y) by minimising the *direction* mismatch
between Δ (treated as ∇_obs) and the gradient ∇_θ L(θ; G(z_x), softmax(z_y))
of a learnable generator G. This is exactly the GRNN setup (Ren et al. 2021)
except that, as in the original paper, we also optimise a soft-label vector.

Generator
---------
* `z_x` is a learnable latent vector of dimension `latent_dim`.
* `z_y` is a learnable 10-dim vector turned into a probability simplex via
  softmax.
* The image branch is a small DCGAN-style decoder that maps `z_x` to a
  1×28×28 image in [0, 1]. We use `GroupNorm`(num_groups=8) instead of
  BatchNorm so that the network is well-behaved at batch size 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import (
    cosine_grad_loss,
    label_entropy,
    mse_grad_loss,
    total_variation,
)


# -----------------------------------------------------------------------------
# Generator
# -----------------------------------------------------------------------------
class GRNNGenerator(nn.Module):
    """Maps two latent vectors to an MNIST image + a soft label."""

    def __init__(self, latent_dim: int = 100, num_classes: int = 10) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        # The image branch keeps a deterministic latent input and uses a
        # learnable internal embedding.
        self.img_fc = nn.Linear(latent_dim, 128 * 7 * 7)
        self.img_decoder = nn.Sequential(
            nn.GroupNorm(8, 128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),  # 7->14
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),   # 14->28
            nn.GroupNorm(8, 32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.label_head = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, z_x: torch.Tensor, z_y: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.img_fc(z_x).view(-1, 128, 7, 7)
        img = self.img_decoder(h)                   # [B, 1, 28, 28] in [0, 1]
        soft = F.softmax(self.label_head(z_y), dim=1)
        return img, soft


# -----------------------------------------------------------------------------
# Attack configuration
# -----------------------------------------------------------------------------
@dataclass
class GRNNConfig:
    latent_dim: int = 100
    num_classes: int = 10
    generator_lr: float = 1e-3
    iterations: int = 1500
    cosine_weight: float = 1.0
    mse_weight: float = 0.0
    tv_weight: float = 1e-4
    label_entropy_weight: float = 0.0
    restart_count: int = 1
    log_every: int = 100


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def _compute_param_grads(model: nn.Module, x: torch.Tensor,
                          target_soft: torch.Tensor,
                          create_graph: bool = False) -> List[torch.Tensor]:
    """Cross-entropy gradient w.r.t. model parameters for a single (x, soft_y).

    `target_soft` is a soft probability vector of shape [B, num_classes].
    """
    logits = model(x)
    log_probs = F.log_softmax(logits, dim=1)
    loss = -(target_soft * log_probs).sum(dim=1).mean()
    grads = torch.autograd.grad(loss, list(model.parameters()),
                                create_graph=create_graph)
    return list(grads)


def _normalize_image_for_model(img_01: torch.Tensor, mean: float, std: float
                                ) -> torch.Tensor:
    """If the model was trained on normalised images, convert [0,1] -> N(0,1)
    via (x - mean) / std before feeding it in.
    """
    return (img_01 - mean) / std


# -----------------------------------------------------------------------------
# Attack loop
# -----------------------------------------------------------------------------
def run_grnn_attack(
    model: nn.Module,
    observed_grad: Sequence[torch.Tensor],
    cfg: GRNNConfig,
    device: torch.device,
    *,
    normalize_mean: Optional[float] = None,
    normalize_std: Optional[float] = None,
    seed: int = 0,
    log_callback=None,
) -> Dict[str, object]:
    """Reconstruct a single MNIST image + label from `observed_grad`.

    Parameters
    ----------
    model : the *exact* model whose gradient produced `observed_grad`.
            We freeze its parameters during reconstruction.
    observed_grad : list[Tensor]
        Per-parameter gradient tensors observed by the attacker (already
        DP-noised if DP is enabled).
    cfg : GRNNConfig
        Attack hyper-parameters.
    normalize_mean / normalize_std : if the model was trained on normalised
        inputs, set these to the dataset's normalisation constants so that the
        generator can output in [0, 1] and the input to the model is properly
        normalised.

    Returns a dict with keys:
        x_hat       : Tensor[1,1,28,28] in [0,1]
        soft_label  : Tensor[1,num_classes]
        label_hat   : int
        loss_curve  : list[float]
        final_loss  : float
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)        # we need grads w.r.t. params for the gradient computation

    # Detach observed gradient — it is *fixed*.
    observed = [g.detach().to(device) for g in observed_grad]

    best: Dict[str, object] = {"final_loss": float("inf")}
    loss_history_best: List[float] = []

    base_seed = int(seed)
    for restart in range(max(1, int(cfg.restart_count))):
        torch.manual_seed(base_seed + restart)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(base_seed + restart)

        gen = GRNNGenerator(latent_dim=cfg.latent_dim,
                            num_classes=cfg.num_classes).to(device)

        # Latents are trainable as well — they carry sample identity.
        z_x = torch.randn(1, cfg.latent_dim, device=device, requires_grad=True)
        z_y = torch.randn(1, cfg.latent_dim, device=device, requires_grad=True)

        opt = torch.optim.Adam(
            list(gen.parameters()) + [z_x, z_y],
            lr=cfg.generator_lr, betas=(0.9, 0.999),
        )

        loss_history: List[float] = []
        for it in range(int(cfg.iterations)):
            opt.zero_grad(set_to_none=True)

            x_hat, soft = gen(z_x, z_y)                  # [1,1,28,28], [1,10]

            if normalize_mean is not None and normalize_std is not None:
                x_in = _normalize_image_for_model(x_hat,
                                                  float(normalize_mean),
                                                  float(normalize_std))
            else:
                x_in = x_hat

            grad_hat = _compute_param_grads(model, x_in, soft,
                                            create_graph=True)

            loss = torch.zeros((), device=device)
            if cfg.cosine_weight > 0:
                loss = loss + cfg.cosine_weight * cosine_grad_loss(grad_hat, observed)
            if cfg.mse_weight > 0:
                loss = loss + cfg.mse_weight * mse_grad_loss(grad_hat, observed)
            if cfg.tv_weight > 0:
                loss = loss + cfg.tv_weight * total_variation(x_hat)
            if cfg.label_entropy_weight > 0:
                loss = loss + cfg.label_entropy_weight * label_entropy(soft)

            loss.backward()
            opt.step()

            lv = float(loss.detach().item())
            loss_history.append(lv)
            if log_callback is not None and (it + 1) % max(1, int(cfg.log_every)) == 0:
                log_callback(restart, it + 1, lv)

        if loss_history[-1] < best["final_loss"]:
            best = {
                "x_hat": x_hat.detach().clone(),
                "soft_label": soft.detach().clone(),
                "label_hat": int(soft.argmax(dim=1).item()),
                "final_loss": loss_history[-1],
                "restart": restart,
            }
            loss_history_best = loss_history

    best["loss_curve"] = loss_history_best
    return best


__all__ = ["GRNNGenerator", "GRNNConfig", "run_grnn_attack"]
