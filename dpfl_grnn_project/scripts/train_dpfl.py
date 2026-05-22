"""Train one DP-FL run on MNIST and dump all artefacts to disk.

Usage
-----
    python -m scripts.train_dpfl --config configs/base.yaml
    python -m scripts.train_dpfl --config configs/base.yaml \
        --override privacy.mechanism=gaussian privacy.epsilon_total=20.0
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict, List

import numpy as np
import torch

from dpfl.data import build_federated_split, load_mnist, make_test_loader
from dpfl.fl import Client, LocalUpdateConfig, Server, evaluate, run_round
from dpfl.logging_utils import CSVLogger, save_json, setup_logger
from dpfl.models import build_model
from dpfl.privacy import SimpleComposition
from dpfl.utils import (
    apply_dotted_overrides,
    get_device,
    load_yaml,
    save_yaml,
    set_seed,
)


# -----------------------------------------------------------------------------
# Argument parsing
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a DP-FL run on MNIST.")
    p.add_argument("--config", type=str, required=True, help="YAML config path")
    p.add_argument("--override", nargs="*", default=[],
                   help="Dotted overrides, e.g. privacy.mechanism=gaussian")
    p.add_argument("--device", type=str, default="auto",
                   help="cpu | cuda | auto")
    return p.parse_args()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    cfg = load_yaml(args.config)
    cfg = apply_dotted_overrides(cfg, args.override)

    seed = int(cfg["seed"])
    set_seed(seed)

    device = get_device(prefer_cuda=(args.device != "cpu")) \
        if args.device == "auto" else torch.device(args.device)

    # --- output directory --------------------------------------------------
    out_root = cfg["output"].get("root", "runs")
    run_name = cfg["output"].get("run_name", "run")
    out_dir = os.path.join(out_root, run_name)
    os.makedirs(out_dir, exist_ok=True)
    save_yaml(cfg, os.path.join(out_dir, "config.yaml"))

    logger = setup_logger(os.path.join(out_dir, "log.txt"))
    logger.info(f"Output directory: {out_dir}")
    logger.info(f"Device: {device}")

    # --- data --------------------------------------------------------------
    train_set, test_set = load_mnist(
        data_dir=cfg["data"].get("data_dir", "./data"),
        normalize=bool(cfg["data"].get("normalize", True)),
        download=True,
    )
    test_loader = make_test_loader(
        test_set,
        batch_size=int(cfg["eval"].get("test_batch_size", 256)),
        num_workers=int(cfg["data"].get("num_workers", 0)),
    )

    num_clients = int(cfg["fl"]["total_clients"])
    split = build_federated_split(cfg["data"], num_clients=num_clients,
                                  seed=seed, train_targets=train_set.targets.numpy())
    sizes = split.sizes()
    logger.info(f"Client sizes: min={min(sizes.values())}, "
                f"max={max(sizes.values())}, "
                f"mean={int(np.mean(list(sizes.values())))}")

    # --- model + server ----------------------------------------------------
    model = build_model(cfg["model"]).to(device)
    server = Server(model, server_lr=float(cfg["fl"].get("server_lr", 1.0)),
                    device=device)

    # --- clients -----------------------------------------------------------
    local_cfg = LocalUpdateConfig(
        epochs=int(cfg["fl"]["local_epochs"]),
        batch_size=int(cfg["fl"]["local_batch_size"]),
        lr=float(cfg["fl"]["client_lr"]),
        optimizer=str(cfg["fl"].get("optimizer", "sgd")),
        momentum=float(cfg["fl"].get("momentum", 0.0)),
        weight_decay=float(cfg["fl"].get("weight_decay", 0.0)),
    )
    clients: List[Client] = []
    for cid in range(num_clients):
        loader = split.client_loader(
            train_set, cid,
            batch_size=local_cfg.batch_size,
            num_workers=int(cfg["data"].get("num_workers", 0)),
            shuffle=True,
        )
        clients.append(Client(cid, loader, local_cfg))

    # --- privacy accountant ------------------------------------------------
    R = int(cfg["fl"]["communication_rounds"])
    accountant = SimpleComposition(
        epsilon_total=float(cfg["privacy"].get("epsilon_total", 0.0)),
        rounds=R,
        mechanism=str(cfg["privacy"]["mechanism"]).lower(),
        delta_total=(float(cfg["privacy"].get("delta_total", 0.0))
                     if str(cfg["privacy"]["mechanism"]).lower() == "gaussian"
                     else None),
    )

    privacy_report: Dict[str, Any] = accountant.report()
    privacy_report["clip_norm"] = float(cfg["privacy"].get("clip_norm", 1.0))
    save_json(privacy_report, os.path.join(out_dir, "privacy_report.json"))

    logger.info(f"Privacy: {privacy_report}")

    # --- metrics logger ----------------------------------------------------
    csv_logger = CSVLogger(os.path.join(out_dir, "metrics.csv"))

    # --- training loop -----------------------------------------------------
    np_rng = np.random.default_rng(seed + 1)
    torch_gen = torch.Generator(device="cpu").manual_seed(seed + 2)

    eval_every = int(cfg["eval"].get("eval_every", 1))
    clip_norm = float(cfg["privacy"].get("clip_norm", 1.0))
    mech = privacy_report["mechanism"]

    for t in range(1, R + 1):
        stats = run_round(
            server=server,
            clients=clients,
            clients_per_round=int(cfg["fl"]["clients_per_round"]),
            rng=np_rng,
            device=device,
            dp_mechanism=mech,
            clip_norm=clip_norm,
            epsilon_round=(accountant.epsilon_round if mech != "none" else None),
            delta_round=(accountant.delta_round if mech == "gaussian" else None),
            torch_generator=torch_gen,
        )
        spent = accountant.step()

        row: Dict[str, Any] = {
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
            test_loss, test_acc = evaluate(server.model, test_loader, device)
            row["test_loss"] = test_loss
            row["test_acc"] = test_acc
            logger.info(
                f"Round {t:>3}/{R} | local_loss={stats['avg_local_loss']:.4f} "
                f"| test_acc={test_acc:.4f} | eps_spent={spent['epsilon_spent']:.3g}"
            )
        else:
            logger.info(
                f"Round {t:>3}/{R} | local_loss={stats['avg_local_loss']:.4f}"
            )

        csv_logger.log(row)

    csv_logger.close()

    # --- checkpoint --------------------------------------------------------
    if bool(cfg["output"].get("save_checkpoint", True)):
        ckpt = {
            "model_state_dict": server.model.state_dict(),
            "config": cfg,
            "privacy_report": privacy_report,
        }
        torch.save(ckpt, os.path.join(out_dir, "checkpoint.pt"))

    logger.info("Done.")


if __name__ == "__main__":
    main()
