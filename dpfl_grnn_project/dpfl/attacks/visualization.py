"""Image-saving helpers for the GRNN attack."""

from __future__ import annotations

import os
from typing import Iterable, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def _to_2d(img: torch.Tensor) -> np.ndarray:
    if img.dim() == 4:
        img = img.squeeze(0)
    if img.dim() == 3:
        img = img.squeeze(0)
    return img.detach().clamp(0, 1).cpu().numpy()


def save_image(img: torch.Tensor, path: str, title: Optional[str] = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = _to_2d(img)
    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    ax.imshow(arr, cmap="gray", vmin=0, vmax=1)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def save_comparison_grid(
    images: Sequence[torch.Tensor],
    labels: Sequence[str],
    path: str,
    cols: Optional[int] = None,
) -> None:
    """Tile a list of reconstructions into a single comparison figure."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    n = len(images)
    if cols is None:
        cols = min(n, 4)
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.8, rows * 1.9))
    axes = np.array(axes).reshape(rows, cols)
    for k, ax in enumerate(axes.flat):
        if k < n:
            ax.imshow(_to_2d(images[k]), cmap="gray", vmin=0, vmax=1)
            ax.set_title(labels[k], fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_loss_curve(losses: Iterable[float], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    losses = list(losses)
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(losses, lw=1.5)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Gradient-matching loss")
    ax.set_title("GRNN attack convergence")
    ax.set_yscale("log")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


__all__ = ["save_image", "save_comparison_grid", "save_loss_curve"]
