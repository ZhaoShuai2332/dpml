"""Run the GRNN gradient-inversion attack under multiple DP conditions.

Workflow per condition (mechanism, epsilon_total):
  1. Build a fresh LeNet (or load `init_checkpoint`).
  2. Pick one victim sample (x*, y*) from MNIST.
  3. Compute the *raw* per-parameter gradient g* = ∇_θ CE(model(x*), y*).
  4. Apply the configured DP mechanism to a *flattened copy* of g* using the
     same clipping bound + simple-composition per-round budget the FL training
     would use. The mapping back to per-parameter shape is exact because
     `parameters_to_vector` is bijective.
  5. Run the GRNN attack on the protected gradient.
  6. Save the reconstruction, label, and MSE/PSNR/SSIM.

We treat the raw model gradient on (x*, y*) as a stand-in for the released
client update Δ. Up to a positive scalar (the client learning rate × #steps)
this is exactly the update produced by a single SGD step at batch size 1,
which is the standard threat model in the gradient-leakage literature
(Zhu et al. 2019, Geiping et al. 2020, Ren et al. 2021).
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from dpfl.attacks import (
    GRNNConfig,
    compute_reconstruction_metrics,
    run_grnn_attack,
    save_comparison_grid,
    save_image,
)
from dpfl.attacks.visualization import save_loss_curve
from dpfl.data import MNIST_MEAN, MNIST_STD, load_mnist_raw
from dpfl.logging_utils import CSVLogger, save_json, setup_logger
from dpfl.models import build_model
from dpfl.privacy import (
    SimpleComposition,
    apply_mechanism,
)
from dpfl.utils import get_device, load_yaml, save_yaml, set_seed


# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GRNN attack runner.")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def _pick_victim(test_set, victim_index: int) -> Tuple[torch.Tensor, int]:
    img_01, label = test_set[victim_index]   # img in [0, 1] via load_mnist_raw
    return img_01.unsqueeze(0), int(label)   # [1, 1, 28, 28]


def _compute_observed_gradient(
    model: torch.nn.Module,
    x_normalised: torch.Tensor,
    y: int,
) -> List[torch.Tensor]:
    """Cross-entropy gradient on a single (x, y) pair."""
    model.zero_grad(set_to_none=True)
    logits = model(x_normalised)
    target = torch.tensor([y], device=x_normalised.device)
    loss = F.cross_entropy(logits, target)
    grads = torch.autograd.grad(loss, list(model.parameters()))
    return [g.detach().clone() for g in grads]


def _grads_to_vec(grads: Sequence[torch.Tensor]) -> torch.Tensor:
    return torch.cat([g.reshape(-1) for g in grads])


def _vec_to_grads(vec: torch.Tensor,
                   like: Sequence[torch.Tensor]) -> List[torch.Tensor]:
    out: List[torch.Tensor] = []
    offset = 0
    for g in like:
        n = g.numel()
        out.append(vec[offset:offset + n].view_as(g))
        offset += n
    assert offset == vec.numel()
    return out


def _condition_tag(mech: str, eps: float) -> str:
    if mech == "none":
        return "no_dp"
    return f"{mech}_eps{eps:g}"


# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    seed = int(cfg["seed"])
    set_seed(seed)
    device = (get_device(prefer_cuda=(args.device != "cpu"))
              if args.device == "auto" else torch.device(args.device))

    out_root = cfg["output"]["root"]
    run_name = cfg["output"].get("run_name", "default")
    out_dir = os.path.join(out_root, run_name)
    os.makedirs(out_dir, exist_ok=True)
    save_yaml(cfg, os.path.join(out_dir, "config.yaml"))

    logger = setup_logger(os.path.join(out_dir, "log.txt"),
                          name=f"grnn.{run_name}")

    # --- data: load MNIST in [0, 1] ---------------------------------------
    _, test_raw = load_mnist_raw(data_dir=cfg["data"].get("data_dir", "./data"),
                                 download=True)
    victim_idx = int(cfg["data"]["victim_index"])
    x_true_01, y_true = _pick_victim(test_raw, victim_idx)
    x_true_01 = x_true_01.to(device)
    logger.info(f"Victim sample index={victim_idx}, label={y_true}")

    # Normalised version for the model.
    x_true_norm = (x_true_01 - MNIST_MEAN) / MNIST_STD

    # --- model -----------------------------------------------------------
    model = build_model(cfg["model"]).to(device)
    ckpt = cfg["model"].get("init_checkpoint", "") or ""
    if ckpt:
        sd = torch.load(ckpt, map_location=device)
        if "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        model.load_state_dict(sd)
        logger.info(f"Loaded init checkpoint from {ckpt}")
    model.eval()

    # --- observed gradient on victim --------------------------------------
    observed_raw = _compute_observed_gradient(model, x_true_norm, y_true)
    flat_obs = _grads_to_vec(observed_raw)
    logger.info(f"Raw gradient: dim={flat_obs.numel()}, ||g||_2={flat_obs.norm().item():.4f}, "
                f"||g||_1={flat_obs.abs().sum().item():.4f}")

    # --- save victim image ------------------------------------------------
    save_image(x_true_01, os.path.join(out_dir, "original.png"),
               title=f"original  y={y_true}")

    # --- attack hyper-params ---------------------------------------------
    g_cfg = cfg["grnn"]
    grnn_cfg = GRNNConfig(
        latent_dim=int(g_cfg["latent_dim"]),
        num_classes=int(g_cfg.get("num_classes", 10)),
        generator_lr=float(g_cfg["generator_lr"]),
        iterations=int(g_cfg["iterations"]),
        cosine_weight=float(g_cfg.get("cosine_weight", 1.0)),
        mse_weight=float(g_cfg.get("mse_weight", 0.0)),
        tv_weight=float(g_cfg.get("tv_weight", 1e-4)),
        label_entropy_weight=float(g_cfg.get("label_entropy_weight", 0.0)),
        restart_count=int(g_cfg.get("restart_count", 1)),
        log_every=int(g_cfg.get("log_every", 100)),
    )

    # --- DP-condition sweep ----------------------------------------------
    rounds_for_comp = int(cfg["attack"]["rounds_for_comp"])
    delta_total = float(cfg["attack"]["delta_total"])
    clip_norm = float(cfg["attack"]["clip_norm"])
    conditions = cfg["attack"]["conditions"]

    # Containers for the final comparison grid + metrics CSV
    grid_images: List[torch.Tensor] = [x_true_01.detach()]
    grid_labels: List[str] = [f"original (y={y_true})"]

    metrics_csv = CSVLogger(os.path.join(out_dir, "metrics.csv"))
    torch_gen = torch.Generator(device="cpu").manual_seed(seed + 7)

    for cond in conditions:
        mech = str(cond["mechanism"]).lower()
        eps_total = float(cond.get("epsilon_total", 0.0))
        tag = _condition_tag(mech, eps_total)
        cond_dir = os.path.join(out_dir, tag)
        os.makedirs(cond_dir, exist_ok=True)

        logger.info(f"--- condition: {tag} ---")

        # Derive per-round budget under simple composition.
        if mech == "none":
            eps_round = float("inf")
            delta_round = 0.0
            protected_vec = flat_obs.clone()
            noise_scale = 0.0
            info_dict: Dict[str, float] = {"mechanism": "none",
                                            "noise_scale": 0.0,
                                            "pre_clip_norm": float(flat_obs.norm().item()),
                                            "post_clip_norm": float(flat_obs.norm().item())}
        else:
            accountant = SimpleComposition(
                epsilon_total=eps_total,
                rounds=rounds_for_comp,
                mechanism=mech,
                delta_total=delta_total if mech == "gaussian" else None,
            )
            eps_round = accountant.epsilon_round
            delta_round = accountant.delta_round

            protected_vec, info = apply_mechanism(
                flat_obs.clone(),
                mechanism=mech,
                clip_norm=clip_norm,
                epsilon_round=eps_round,
                delta_round=delta_round if mech == "gaussian" else None,
                generator=torch_gen,
            )
            noise_scale = info.noise_scale
            info_dict = info.to_dict()
            logger.info(
                f"  eps_round={eps_round:.4g} delta_round={delta_round:.4g} "
                f"clip={clip_norm} noise={noise_scale:.4g} "
                f"||g||_pre={info.pre_clip_norm:.3f} ||g||_post={info.post_clip_norm:.3f}"
            )

        observed_grad = _vec_to_grads(protected_vec, observed_raw)

        # --- attack -----------------------------------------------------
        def _cb(restart, it, loss):
            if it % max(1, grnn_cfg.log_every) == 0:
                logger.info(f"    [restart {restart}] iter {it}: loss={loss:.4g}")

        result = run_grnn_attack(
            model=model,
            observed_grad=observed_grad,
            cfg=grnn_cfg,
            device=device,
            normalize_mean=MNIST_MEAN,
            normalize_std=MNIST_STD,
            seed=seed,
            log_callback=_cb,
        )

        # --- save artefacts --------------------------------------------
        x_hat = result["x_hat"].to(device)
        label_hat = int(result["label_hat"])

        save_image(x_hat, os.path.join(cond_dir, "reconstructed.png"),
                   title=f"{tag}  y_hat={label_hat}")
        save_loss_curve(result["loss_curve"],
                        os.path.join(cond_dir, "loss_curve.png"))

        m = compute_reconstruction_metrics(x_hat, x_true_01,
                                           label_hat=label_hat,
                                           label_true=y_true)
        m.update({
            "condition": tag,
            "mechanism": mech,
            "epsilon_total": eps_total if mech != "none" else "",
            "epsilon_round": eps_round if mech != "none" else "",
            "delta_round": delta_round if mech == "gaussian" else "",
            "noise_scale": noise_scale,
            "final_match_loss": float(result["final_loss"]),
        })
        save_json(m, os.path.join(cond_dir, "metrics.json"))

        metrics_csv.log({
            "condition": tag,
            "mechanism": mech,
            "epsilon_total": eps_total if mech != "none" else "",
            "epsilon_round": eps_round if mech != "none" else "",
            "delta_round": delta_round if mech == "gaussian" else "",
            "noise_scale": noise_scale,
            "mse": m["mse"],
            "psnr": m["psnr"],
            "ssim": m["ssim"],
            "label_true": y_true,
            "label_hat": label_hat,
            "label_correct": int(label_hat == y_true),
            "final_match_loss": float(result["final_loss"]),
        })

        grid_images.append(x_hat.detach())
        grid_labels.append(f"{tag}\nPSNR={m['psnr']:.1f}\nSSIM={m['ssim']:.2f}")

    metrics_csv.close()

    save_comparison_grid(grid_images, grid_labels,
                          os.path.join(out_dir, "comparison_grid.png"),
                          cols=min(len(grid_images), 4))

    logger.info(f"All conditions done. Output dir: {out_dir}")


if __name__ == "__main__":
    main()
