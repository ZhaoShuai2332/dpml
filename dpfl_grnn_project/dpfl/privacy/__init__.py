"""Privacy package.

Exports clipping primitives, DP mechanisms (Laplace / Gaussian) and the
simple-composition accountant.

We use a lazy ``__getattr__`` so that the accountant module can be imported
without pulling in torch. This keeps the pure-Python tests in
``tests/test_privacy_accountant.py`` independent of the deep-learning stack.
"""

from __future__ import annotations

from .accountant import (
    SimpleComposition,
    per_round_budget,
    cumulative_budget,
)

__all__ = [
    "clip_l1",
    "clip_l2",
    "l1_norm",
    "l2_norm",
    "apply_mechanism",
    "gaussian_mechanism",
    "laplace_mechanism",
    "gaussian_sigma",
    "laplace_scale",
    "SimpleComposition",
    "per_round_budget",
    "cumulative_budget",
]


# Names that live in torch-dependent submodules. Imported on first access so
# that ``from dpfl.privacy.accountant import ...`` does not require torch.
_LAZY_ATTRS = {
    "clip_l1": ("dpfl.privacy.clipping", "clip_l1"),
    "clip_l2": ("dpfl.privacy.clipping", "clip_l2"),
    "l1_norm": ("dpfl.privacy.clipping", "l1_norm"),
    "l2_norm": ("dpfl.privacy.clipping", "l2_norm"),
    "apply_mechanism": ("dpfl.privacy.mechanisms", "apply_mechanism"),
    "gaussian_mechanism": ("dpfl.privacy.mechanisms", "gaussian_mechanism"),
    "laplace_mechanism": ("dpfl.privacy.mechanisms", "laplace_mechanism"),
    "gaussian_sigma": ("dpfl.privacy.mechanisms", "gaussian_sigma"),
    "laplace_scale": ("dpfl.privacy.mechanisms", "laplace_scale"),
}


def __getattr__(name: str):
    if name in _LAZY_ATTRS:
        module_name, attr = _LAZY_ATTRS[name]
        import importlib
        module = importlib.import_module(module_name)
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
