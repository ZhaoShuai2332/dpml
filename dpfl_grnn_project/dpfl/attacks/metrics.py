"""Reconstruction-quality metrics: MSE, PSNR, SSIM.

All metrics expect images in [0, 1]. The PSNR/SSIM use the scikit-image
implementations because they are well-tested and produce the same numbers as
those reported in the GRNN/DLG papers.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio as _psnr
from skimage.metrics import structural_similarity as _ssim


def _to_numpy_2d(img: torch.Tensor) -> np.ndarray:
    """[1,1,H,W] or [1,H,W] -> [H,W] in [0,1] (clipped)."""
    if img.dim() == 4:
        img = img.squeeze(0)
    if img.dim() == 3:
        img = img.squeeze(0)
    return img.detach().clamp(0.0, 1.0).cpu().numpy()


def compute_reconstruction_metrics(
    img_hat: torch.Tensor,
    img_true: torch.Tensor,
    label_hat: int | None = None,
    label_true: int | None = None,
) -> Dict[str, float]:
    """Return {mse, psnr, ssim, label_correct} for a single reconstruction."""
    a = _to_numpy_2d(img_hat)
    b = _to_numpy_2d(img_true)

    mse = float(((a - b) ** 2).mean())
    psnr_val = float(_psnr(b, a, data_range=1.0)) if mse > 0 else float("inf")
    # win_size must be odd and <= image side. 7 works for 28x28.
    ssim_val = float(_ssim(b, a, data_range=1.0, win_size=7))

    out = {"mse": mse, "psnr": psnr_val, "ssim": ssim_val}
    if label_hat is not None and label_true is not None:
        out["label_correct"] = int(label_hat == label_true)
        out["label_true"] = int(label_true)
        out["label_hat"] = int(label_hat)
    return out


__all__ = ["compute_reconstruction_metrics"]
