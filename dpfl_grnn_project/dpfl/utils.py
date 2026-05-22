"""General utilities: reproducibility, device handling, parameter helpers."""

from __future__ import annotations

import os
import random
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters


# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # The following two lines slightly hurt performance but make CUDA
    # convolutions deterministic. We enable them by default — performance is
    # not the bottleneck for MNIST.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# -----------------------------------------------------------------------------
# Device handling
# -----------------------------------------------------------------------------
def get_device(prefer_cuda: bool = True) -> torch.device:
    """Return cuda if available (and requested), else cpu."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# -----------------------------------------------------------------------------
# Parameter vectorisation helpers
# -----------------------------------------------------------------------------
def model_to_vector(model: nn.Module) -> torch.Tensor:
    """Return a *cloned, detached* 1-D copy of all trainable parameters."""
    return parameters_to_vector([p.detach() for p in model.parameters()]).clone()


def vector_to_model(vec: torch.Tensor, model: nn.Module) -> None:
    """In-place: copy a 1-D parameter vector back into a model."""
    vector_to_parameters(vec, model.parameters())


def clone_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Deep copy of state dict on the same device."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


# -----------------------------------------------------------------------------
# Config helpers
# -----------------------------------------------------------------------------
def deep_update(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge `overrides` into `base` (returns a new dict)."""
    out = dict(base)
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def apply_dotted_overrides(cfg: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    """Apply ['a.b=1', 'c=foo'] style overrides to `cfg`. Values are parsed as YAML."""
    import yaml

    cfg = dict(cfg)
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"Override '{ov}' must look like key.path=value")
        key, value = ov.split("=", 1)
        try:
            value = yaml.safe_load(value)
        except yaml.YAMLError:
            pass  # keep as string
        path = key.split(".")
        node = cfg
        for k in path[:-1]:
            if k not in node or not isinstance(node[k], dict):
                node[k] = {}
            node = node[k]
        node[path[-1]] = value
    return cfg


def load_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML config file."""
    import yaml

    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_yaml(obj: Dict[str, Any], path: str) -> None:
    """Save a Python dict as YAML."""
    import yaml

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


# -----------------------------------------------------------------------------
# Iteration helpers
# -----------------------------------------------------------------------------
def batched(seq: Iterable, batch_size: int) -> Iterable[List]:
    """Yield successive chunks of size `batch_size` from `seq`."""
    buf: List = []
    for x in seq:
        buf.append(x)
        if len(buf) == batch_size:
            yield buf
            buf = []
    if buf:
        yield buf


__all__ = [
    "set_seed",
    "get_device",
    "model_to_vector",
    "vector_to_model",
    "clone_state_dict",
    "deep_update",
    "apply_dotted_overrides",
    "load_yaml",
    "save_yaml",
    "batched",
]
