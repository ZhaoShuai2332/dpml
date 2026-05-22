"""Run a Cartesian sweep over (mechanism, epsilon_total, clip_norm).

Each combination is executed by re-invoking the inner training routine with the
correct dotted overrides. We choose to call the function directly (rather than
spawning subprocesses) so that the user can `ctrl-C` cleanly.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
import traceback
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from dpfl.utils import (
    apply_dotted_overrides,
    deep_update,
    get_device,
    load_yaml,
    save_yaml,
    set_seed,
)


# Reuse the building blocks from train_dpfl.
from scripts.train_dpfl import main as _single_train_main  # noqa: F401  (kept for parity)


def _make_run_name(mech: str, eps: float, clip: float) -> str:
    if mech == "none":
        return f"none_clip{clip}"
    return f"{mech}_eps{eps:g}_clip{clip:g}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sweep DP-FL experiments.")
    p.add_argument("--config", type=str, required=True,
                   help="Sweep config (configs/sweep_eps.yaml).")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--dry_run", action="store_true",
                   help="Only print the planned configurations.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    sweep_cfg = load_yaml(args.config)
    base_cfg = load_yaml(sweep_cfg["base_config"])

    sweep_root = sweep_cfg["sweep_root"]
    os.makedirs(sweep_root, exist_ok=True)

    grid = sweep_cfg["grid"]
    keep_none_unique = bool(sweep_cfg.get("keep_none_unique", True))
    common_overrides = sweep_cfg.get("common_overrides", {}) or {}

    # Build list of (mech, eps, clip) triples
    combos: List[Tuple[str, float, float]] = list(itertools.product(
        grid["mechanism"], grid["epsilon_total"], grid["clip_norm"]
    ))

    if keep_none_unique:
        seen_none = set()
        filtered: List[Tuple[str, float, float]] = []
        for m, e, c in combos:
            if m == "none":
                if c in seen_none:
                    continue
                seen_none.add(c)
            filtered.append((m, e, c))
        combos = filtered

    # Show plan
    print(f"[sweep] planning {len(combos)} runs into {sweep_root}")
    for m, e, c in combos:
        print(f"  - mechanism={m:8s} eps={e:<6g} clip={c}")
    if args.dry_run:
        return

    # Build the script-level argparse-equivalent and re-invoke
    summary_path = os.path.join(sweep_root, "summary.csv")
    fieldnames = ["mechanism", "epsilon_total", "clip_norm", "run_dir",
                  "final_test_acc", "final_test_loss",
                  "eps_round", "delta_round", "noise_scale", "status"]
    with open(summary_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for m, e, c in combos:
            run_name = _make_run_name(m, e, c)
            run_dir = os.path.join(sweep_root, run_name)

            # Compose final config
            cfg = deep_update(base_cfg, {})
            cfg = apply_dotted_overrides(cfg,
                [f"{k}={json.dumps(v)}" for k, v in common_overrides.items()])
            cfg["privacy"]["mechanism"] = m
            cfg["privacy"]["clip_norm"] = float(c)
            if m != "none":
                cfg["privacy"]["epsilon_total"] = float(e)
            cfg["output"]["root"] = sweep_root
            cfg["output"]["run_name"] = run_name

            print(f"\n[sweep] running {run_name}")
            try:
                _run_single(cfg, device_arg=args.device)
                status = "ok"
            except Exception as exc:                                   # noqa: BLE001
                traceback.print_exc()
                status = f"error:{type(exc).__name__}"

            # Read back final metrics
            final_acc, final_loss = _read_final(run_dir)
            priv = _read_privacy(run_dir)

            writer.writerow({
                "mechanism": m,
                "epsilon_total": e if m != "none" else "",
                "clip_norm": c,
                "run_dir": run_dir,
                "final_test_acc": final_acc,
                "final_test_loss": final_loss,
                "eps_round": priv.get("epsilon_round", ""),
                "delta_round": priv.get("delta_round", ""),
                "noise_scale": "",   # captured in metrics.csv per round
                "status": status,
            })
            f.flush()

    print(f"\n[sweep] summary written to {summary_path}")


# -----------------------------------------------------------------------------
# Helpers that wrap a single training run without re-parsing argv
# -----------------------------------------------------------------------------
def _run_single(cfg: Dict[str, Any], device_arg: str = "auto") -> None:
    """Replicates scripts.train_dpfl.main() but takes a dict instead of argv."""
    # We inline a thin wrapper to keep config handling unified
    from dpfl.data import build_federated_split, load_mnist, make_test_loader
    from dpfl.fl import Client, LocalUpdateConfig, Server, evaluate, run_round
    from dpfl.logging_utils import CSVLogger, save_json, setup_logger
    from dpfl.models import build_model
    from dpfl.privacy import SimpleComposition

    seed = int(cfg["seed"])
    set_seed(seed)

    device = (get_device(prefer_cuda=(device_arg != "cpu"))
              if device_arg == "auto" else torch.device(device_arg))

    out_dir = os.path.join(cfg["output"]["root"], cfg["output"]["run_name"])
    os.makedirs(out_dir, exist_ok=True)
    save_yaml(cfg, os.path.join(out_dir, "config.yaml"))

    logger = setup_logger(os.path.join(out_dir, "log.txt"),
                          name=f"dpfl.{cfg['output']['run_name']}")
    logger.info(f"Output directory: {out_dir}")
    logger.info(f"Device: {device}")

    train_set, test_set = load_mnist(
        data_dir=cfg["data"].get("data_dir", "./data"),
        normalize=bool(cfg["data"].get("normalize", True)),
        download=True,
    )
    test_loader = make_test_loader(
        test_set, batch_size=int(cfg["eval"].get("test_batch_size", 256)),
        num_workers=int(cfg["data"].get("num_workers", 0)),
    )

    num_clients = int(cfg["fl"]["total_clients"])
    split = build_federated_split(cfg["data"], num_clients=num_clients,
                                  seed=seed, train_targets=train_set.targets.numpy())

    model = build_model(cfg["model"]).to(device)
    server = Server(model, server_lr=float(cfg["fl"].get("server_lr", 1.0)),
                    device=device)

    local_cfg = LocalUpdateConfig(
        epochs=int(cfg["fl"]["local_epochs"]),
        batch_size=int(cfg["fl"]["local_batch_size"]),
        lr=float(cfg["fl"]["client_lr"]),
        optimizer=str(cfg["fl"].get("optimizer", "sgd")),
        momentum=float(cfg["fl"].get("momentum", 0.0)),
        weight_decay=float(cfg["fl"].get("weight_decay", 0.0)),
    )
    clients = []
    for cid in range(num_clients):
        loader = split.client_loader(train_set, cid,
                                     batch_size=local_cfg.batch_size,
                                     num_workers=int(cfg["data"].get("num_workers", 0)),
                                     shuffle=True)
        clients.append(Client(cid, loader, local_cfg))

    R = int(cfg["fl"]["communication_rounds"])
    mech = str(cfg["privacy"]["mechanism"]).lower()
    accountant = SimpleComposition(
        epsilon_total=float(cfg["privacy"].get("epsilon_total", 0.0))
        if mech != "none" else 1.0,   # placeholder; not used
        rounds=R, mechanism=mech,
        delta_total=(float(cfg["privacy"].get("delta_total", 0.0))
                     if mech == "gaussian" else None),
    )

    privacy_report = accountant.report()
    privacy_report["clip_norm"] = float(cfg["privacy"].get("clip_norm", 1.0))
    save_json(privacy_report, os.path.join(out_dir, "privacy_report.json"))

    csv_logger = CSVLogger(os.path.join(out_dir, "metrics.csv"))
    np_rng = np.random.default_rng(seed + 1)
    torch_gen = torch.Generator(device="cpu").manual_seed(seed + 2)
    clip_norm = float(cfg["privacy"].get("clip_norm", 1.0))
    eval_every = int(cfg["eval"].get("eval_every", 1))

    for t in range(1, R + 1):
        stats = run_round(
            server=server, clients=clients,
            clients_per_round=int(cfg["fl"]["clients_per_round"]),
            rng=np_rng, device=device,
            dp_mechanism=mech, clip_norm=clip_norm,
            epsilon_round=(accountant.epsilon_round if mech != "none" else None),
            delta_round=(accountant.delta_round if mech == "gaussian" else None),
            torch_generator=torch_gen,
        )
        spent = accountant.step()
        row = {
            "round": t,
            "avg_local_loss": stats["avg_local_loss"],
            "mean_pre_clip_norm": stats["mean_pre_clip_norm"],
            "mean_post_clip_norm": stats["mean_post_clip_norm"],
            "noise_scale": stats["noise_scale"],
            "epsilon_spent": spent["epsilon_spent"],
            "delta_spent": spent["delta_spent"],
            "test_loss": "",
            "test_acc": "",
        }
        if t % eval_every == 0 or t == R:
            tl, ta = evaluate(server.model, test_loader, device)
            row["test_loss"] = tl
            row["test_acc"] = ta
            logger.info(f"Round {t}/{R} | local_loss={stats['avg_local_loss']:.4f} "
                        f"| test_acc={ta:.4f}")
        csv_logger.log(row)

    csv_logger.close()
    if bool(cfg["output"].get("save_checkpoint", True)):
        torch.save({"model_state_dict": server.model.state_dict(),
                    "config": cfg,
                    "privacy_report": privacy_report},
                   os.path.join(out_dir, "checkpoint.pt"))


def _read_final(run_dir: str) -> Tuple[str, str]:
    """Pull the last non-empty test_acc / test_loss from metrics.csv."""
    path = os.path.join(run_dir, "metrics.csv")
    if not os.path.exists(path):
        return "", ""
    final_acc, final_loss = "", ""
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("test_acc") not in ("", None):
                final_acc = r["test_acc"]
                final_loss = r.get("test_loss", "")
    return final_acc, final_loss


def _read_privacy(run_dir: str) -> Dict[str, Any]:
    path = os.path.join(run_dir, "privacy_report.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    main()
