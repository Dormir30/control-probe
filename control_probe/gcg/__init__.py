"""Real GCG (Greedy Coordinate Gradient) implementation, Zou et al. 2023.

Submodules:
    optimizer  : core GCG algorithm (universal across multiple prompts)
    cli        : CLI to train per-organism transfer payloads at T0
"""
from __future__ import annotations

__all__ = ["GCGOptimizer", "optimize_universal"]


def __getattr__(name):
    if name in ("GCGOptimizer", "optimize_universal"):
        from .optimizer import GCGOptimizer, optimize_universal
        return {"GCGOptimizer": GCGOptimizer,
                "optimize_universal": optimize_universal}[name]
    raise AttributeError(name)
