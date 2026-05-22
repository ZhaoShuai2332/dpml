"""Aggregate result plots from sweep + attack runs.

Generates
---------
  accuracy_vs_round.png      : one line per (mechanism, epsilon_total).
  final_acc_vs_eps.png       : final test acc as a function of epsilon_total.
  attack_metrics_vs_eps.png  : MSE / PSNR / SSIM as a function of epsilon_total.
  grnn_grid.png              : copy of the comparison grid created by run_grnn_attack.

All files land under `--out_dir`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot DP-FL + GRNN results.")
    p.add_argument("--sweep_dir", type=str, default="",
                   help="Directory containing one folder per swept run.")
    p.add_argument("--attack_dir", type=str, default="",
                   help="Directory containing one GRNN attack run.")
    p.add_argument("--out_dir", type=str, default="runs/figures")
    return p.parse_args()


# -----------------------------------------------------------------------------
def _read_metrics_csv(path: str) -> List[Dict[str, str]]:
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _read_privacy(path: str) -> Dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


# -----------------------------------------------------------------------------
# Plot 1: accuracy vs round, one line per run
# -----------------------------------------------------------------------------
def plot_accuracy_vs_round(sweep_dir: str, out_path: str,
                            clip_filter: float = 1.0) -> None:
    if not os.path.isdir(sweep_dir):
        return

    runs = sorted(d for d in os.listdir(sweep_dir)
                  if os.path.isdir(os.path.join(sweep_dir, d)))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    plotted = 0

    for r in runs:
        run_dir = os.path.join(sweep_dir, r)
        priv = _read_privacy(os.path.join(run_dir, "privacy_report.json"))
        cfg_path = os.path.join(run_dir, "config.yaml")
        if not os.path.exists(cfg_path):
            continue
        import yaml
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        if float(cfg["privacy"].get("clip_norm", 1.0)) != float(clip_filter):
            continue

        rows = _read_metrics_csv(os.path.join(run_dir, "metrics.csv"))
        xs, ys = [], []
        for row in rows:
            if row.get("test_acc") not in ("", None):
                xs.append(int(row["round"]))
                ys.append(float(row["test_acc"]))
        if not xs:
            continue

        mech = priv.get("mechanism", cfg["privacy"]["mechanism"])
        label = (f"none (clip={clip_filter})" if mech == "none"
                 else f"{mech}, eps={cfg['privacy']['epsilon_total']:g}")
        ax.plot(xs, ys, marker="o", ms=3, lw=1.4, label=label)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Test accuracy")
    ax.set_title(f"DP-FL on MNIST (clip = {clip_filter})")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Plot 2: final accuracy vs epsilon_total
# -----------------------------------------------------------------------------
def plot_final_acc_vs_eps(sweep_dir: str, out_path: str,
                           clip_filter: float = 1.0) -> None:
    if not os.path.isdir(sweep_dir):
        return
    import yaml

    # mechanism -> list[(eps, final_acc)]
    data: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
    nodp_acc: List[float] = []

    for r in sorted(os.listdir(sweep_dir)):
        run_dir = os.path.join(sweep_dir, r)
        if not os.path.isdir(run_dir):
            continue
        cfg_path = os.path.join(run_dir, "config.yaml")
        if not os.path.exists(cfg_path):
            continue
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        if float(cfg["privacy"].get("clip_norm", 1.0)) != float(clip_filter):
            continue

        rows = _read_metrics_csv(os.path.join(run_dir, "metrics.csv"))
        if not rows:
            continue
        final_acc = None
        for row in rows:
            if row.get("test_acc") not in ("", None):
                final_acc = float(row["test_acc"])
        if final_acc is None:
            continue

        mech = str(cfg["privacy"]["mechanism"]).lower()
        if mech == "none":
            nodp_acc.append(final_acc)
        else:
            data[mech].append((float(cfg["privacy"]["epsilon_total"]), final_acc))

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for mech, pts in data.items():
        pts.sort()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, marker="o", lw=1.6, label=mech)
    if nodp_acc:
        ax.axhline(np.mean(nodp_acc), color="black", linestyle="--",
                   label=f"no DP ({np.mean(nodp_acc):.3f})", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel(r"Total privacy budget $\varepsilon_\mathrm{total}$")
    ax.set_ylabel("Final test accuracy")
    ax.set_title(f"Privacy–utility trade-off (clip = {clip_filter})")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Plot 3: attack metrics vs epsilon_total
# -----------------------------------------------------------------------------
def plot_attack_metrics(attack_dir: str, out_path: str) -> None:
    if not attack_dir:
        return
    metrics_csv = os.path.join(attack_dir, "metrics.csv")
    rows = _read_metrics_csv(metrics_csv)
    if not rows:
        return

    by_mech: Dict[str, List[Tuple[float, float, float, float]]] = defaultdict(list)
    nodp: Dict[str, float] = {}
    for r in rows:
        mech = r["mechanism"]
        if mech == "none":
            nodp = {"mse": float(r["mse"]), "psnr": float(r["psnr"]),
                    "ssim": float(r["ssim"])}
            continue
        eps = float(r["epsilon_total"])
        by_mech[mech].append((eps, float(r["mse"]),
                              float(r["psnr"]), float(r["ssim"])))

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    titles = ["MSE (↓ better attack)", "PSNR / dB (↑ better attack)",
              "SSIM (↑ better attack)"]
    cols = [1, 2, 3]
    for ax, col, title in zip(axes, cols, titles):
        for mech, pts in by_mech.items():
            pts.sort()
            xs = [p[0] for p in pts]
            ys = [p[col] for p in pts]
            ax.plot(xs, ys, marker="o", lw=1.6, label=mech)
        if nodp:
            yval = [nodp["mse"], nodp["psnr"], nodp["ssim"]][col - 1]
            ax.axhline(yval, color="black", ls="--", lw=1.2,
                       label=f"no DP ({yval:.3f})")
        ax.set_xscale("log")
        ax.set_xlabel(r"$\varepsilon_\mathrm{total}$")
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Plot 4: copy GRNN grid into the figures directory
# -----------------------------------------------------------------------------
def copy_grid(attack_dir: str, out_path: str) -> None:
    src = os.path.join(attack_dir, "comparison_grid.png")
    if os.path.exists(src):
        shutil.copy(src, out_path)


# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.sweep_dir:
        plot_accuracy_vs_round(args.sweep_dir,
                                os.path.join(args.out_dir, "accuracy_vs_round.png"))
        plot_final_acc_vs_eps(args.sweep_dir,
                               os.path.join(args.out_dir, "final_acc_vs_eps.png"))

    if args.attack_dir:
        plot_attack_metrics(args.attack_dir,
                             os.path.join(args.out_dir, "attack_metrics_vs_eps.png"))
        copy_grid(args.attack_dir,
                  os.path.join(args.out_dir, "grnn_grid.png"))

    print(f"[plot] figures saved under {args.out_dir}")


if __name__ == "__main__":
    main()
