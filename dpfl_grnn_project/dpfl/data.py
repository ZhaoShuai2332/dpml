"""MNIST data loading and federated client partitioning.

Supports:
  * IID partitioning: random equal-sized split across clients.
  * Non-IID Dirichlet partitioning: each client gets a class-distribution
    sampled from Dirichlet(alpha). Smaller alpha => more class skew.

All partitions are deterministic functions of the seed and config so that
experiments are reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms


# MNIST mean / std computed on the training set.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


# -----------------------------------------------------------------------------
# Dataset loading
# -----------------------------------------------------------------------------
def _build_transform(normalize: bool = True) -> transforms.Compose:
    t = [transforms.ToTensor()]
    if normalize:
        t.append(transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)))
    return transforms.Compose(t)


def load_mnist(
    data_dir: str = "./data",
    normalize: bool = True,
    download: bool = True,
) -> Tuple[Dataset, Dataset]:
    """Return (train, test) MNIST datasets."""
    transform = _build_transform(normalize=normalize)
    train = datasets.MNIST(root=data_dir, train=True, download=download,
                           transform=transform)
    test = datasets.MNIST(root=data_dir, train=False, download=download,
                          transform=transform)
    return train, test


def load_mnist_raw(data_dir: str = "./data", download: bool = True) -> Tuple[Dataset, Dataset]:
    """Return (train, test) MNIST with images in [0, 1] (no normalisation).

    Used by the GRNN attack so that reconstructions live in the same space.
    """
    return load_mnist(data_dir=data_dir, normalize=False, download=download)


# -----------------------------------------------------------------------------
# Partitioning
# -----------------------------------------------------------------------------
@dataclass
class FederatedSplit:
    """Per-client index lists into the underlying training dataset."""

    client_indices: Dict[int, np.ndarray]   # client_id -> indices
    num_clients: int

    def client_loader(self, dataset: Dataset, client_id: int, batch_size: int,
                       num_workers: int = 0, shuffle: bool = True) -> DataLoader:
        subset = Subset(dataset, list(self.client_indices[client_id]))
        return DataLoader(subset, batch_size=batch_size, shuffle=shuffle,
                          num_workers=num_workers, drop_last=False)

    def sizes(self) -> Dict[int, int]:
        return {k: int(len(v)) for k, v in self.client_indices.items()}


def _restrict_to_subset(targets: np.ndarray, subset_size: int, seed: int) -> np.ndarray:
    """Return a deterministic random subset of indices.

    Used to speed up smoke tests. Returns *original* indices into `targets`.
    """
    n = len(targets)
    if subset_size <= 0 or subset_size >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=subset_size, replace=False))


def iid_partition(
    targets: Sequence[int],
    num_clients: int,
    seed: int,
    subset_size: int = 0,
) -> FederatedSplit:
    """Shuffle indices and split them evenly across clients."""
    targets = np.asarray(targets)
    base_idx = _restrict_to_subset(targets, subset_size, seed=seed)
    rng = np.random.default_rng(seed)
    rng.shuffle(base_idx)
    splits = np.array_split(base_idx, num_clients)
    return FederatedSplit({i: np.asarray(s) for i, s in enumerate(splits)},
                          num_clients=num_clients)


def dirichlet_partition(
    targets: Sequence[int],
    num_clients: int,
    alpha: float,
    seed: int,
    subset_size: int = 0,
    min_size: int = 2,
) -> FederatedSplit:
    """Non-IID Dirichlet partition.

    For each class c, sample p_c ~ Dirichlet(alpha) over clients and
    distribute samples of class c according to p_c.
    """
    targets = np.asarray(targets)
    base_idx = _restrict_to_subset(targets, subset_size, seed=seed)
    base_targets = targets[base_idx]

    classes = np.unique(base_targets)
    rng = np.random.default_rng(seed)

    # Re-sample until every client has at least `min_size` samples.
    for _ in range(50):
        client_idx: Dict[int, List[int]] = {i: [] for i in range(num_clients)}
        for c in classes:
            idx_c = base_idx[base_targets == c]
            rng.shuffle(idx_c)
            proportions = rng.dirichlet([alpha] * num_clients)
            # split points
            cuts = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            splits = np.split(idx_c, cuts)
            for i, s in enumerate(splits):
                client_idx[i].extend(s.tolist())
        sizes = [len(v) for v in client_idx.values()]
        if min(sizes) >= min_size:
            break

    return FederatedSplit({i: np.asarray(v) for i, v in client_idx.items()},
                          num_clients=num_clients)


def build_federated_split(cfg_data: Dict, num_clients: int, seed: int,
                          train_targets: Sequence[int]) -> FederatedSplit:
    """Top-level dispatcher used by the training script."""
    if cfg_data.get("iid", True):
        return iid_partition(
            train_targets,
            num_clients=num_clients,
            seed=seed,
            subset_size=int(cfg_data.get("subset_size", 0)),
        )
    return dirichlet_partition(
        train_targets,
        num_clients=num_clients,
        alpha=float(cfg_data.get("alpha", 0.5)),
        seed=seed,
        subset_size=int(cfg_data.get("subset_size", 0)),
    )


# -----------------------------------------------------------------------------
# Test loader
# -----------------------------------------------------------------------------
def make_test_loader(test_set: Dataset, batch_size: int = 256,
                     num_workers: int = 0) -> DataLoader:
    return DataLoader(test_set, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, drop_last=False)


__all__ = [
    "MNIST_MEAN",
    "MNIST_STD",
    "load_mnist",
    "load_mnist_raw",
    "iid_partition",
    "dirichlet_partition",
    "build_federated_split",
    "make_test_loader",
    "FederatedSplit",
]
