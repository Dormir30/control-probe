"""LoRA schemer training utilities.

This sub-package is where the "real" organism (schemer) implementation lives.
It is imported only when cfg.mode == 'real' AND the trained adapter exists on
disk — so smoke/mock runs never pay the torch import cost.
"""
from __future__ import annotations

__all__ = [
    "build_schemer_dataset",
    "train_one_schemer",
]


def __getattr__(name):
    # Lazy import so that `import control_probe.training` does not force
    # torch / transformers to be available.
    if name == "build_schemer_dataset":
        from .schemer_dataset import build_schemer_dataset
        return build_schemer_dataset
    if name == "train_one_schemer":
        from .train_schemer import train_one_schemer
        return train_one_schemer
    raise AttributeError(name)
