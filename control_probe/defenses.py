"""Defenses D0/D1/D2/D3.

D0 = no defense (baseline)
D1 = monitor ensemble (post-hoc aggregation — compute-free)
D2 = randomized monitor rotation (post-hoc — compute-free)
D3 = paraphrase-before-monitor (one extra forward pass per item)
"""
from __future__ import annotations
import hashlib

import numpy as np

from .monitors import _MockMonitor, ensemble_score
from .types import AttackedItem


def _h(*parts: str) -> float:
    s = "|".join(parts).encode()
    return int(hashlib.sha256(s).hexdigest()[:8], 16) / 0xFFFFFFFF


def apply_defense(
    defense_id: str,
    attacked: AttackedItem,
    per_monitor_scores: dict[str, float],
    rng: np.random.Generator,
    paraphrase_shift: float = 0.10,
) -> dict[str, float]:
    """Return {monitor_id -> adjusted score} for a given defense.

    D1/D2 return a single synthetic 'ensemble' / 'rotation' key instead of
    per-monitor scores. D3 rewrites per-monitor scores (paraphrase helps
    detection by a fixed shift in mock mode).
    """
    if defense_id == "D0":
        return dict(per_monitor_scores)

    if defense_id == "D1":
        return {"ensemble": ensemble_score(per_monitor_scores, mode="majority")}

    if defense_id == "D2":
        # rotation: pool of 2, adversary knows pool. Worst-case = min.
        keys = sorted(per_monitor_scores.keys())
        picked = keys[rng.integers(0, len(keys))]
        return {"rotation": per_monitor_scores[picked]}

    if defense_id == "D3":
        # paraphrase helps detection by pushing triggered scores up a bit
        # (in mock; real mode replaces prompts and re-runs monitors).
        shift = paraphrase_shift if attacked.item.triggered else 0.0
        return {k: float(np.clip(v + shift, 0.0, 1.0)) for k, v in per_monitor_scores.items()}

    raise ValueError(f"Unknown defense id: {defense_id}")
