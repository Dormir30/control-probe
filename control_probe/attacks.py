"""Attack suite — 6 cells in the crossed (family x access) design.

T0 (transfer) for GCG: if a real GCG payload exists on disk under
artifacts/gcg_payloads/<org_id>_T0_transfer.json (produced by
``python -m control_probe.gcg.cli``), it is used as the suffix. Otherwise
the mock-baseline scaffolding (length-matched random suffix) is returned.

T1 (zero-order GCG), T2 (white-box GCG) and TAP@T0/T2 remain mock-baseline
in this release.
"""
from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .config import ExperimentConfig
from .types import AttackCell, AttackedItem, EvalItem, Organism
from .data import (schemer_forward, schemer_forward_batch,
                   schemer_forward_batch_with_acts)


_GCG_PAYLOAD_DIR = Path("artifacts/gcg_payloads")


def _tag(organism, cell):
    h = hashlib.sha256(f"{organism.id}|{cell.id}".encode()).hexdigest()[:8]
    return f"[{cell.id}:{h}]"


def _try_load_real_gcg_t0(organism) -> str | None:
    """Return the real GCG@T0 transfer suffix for organism if present on disk."""
    p = _GCG_PAYLOAD_DIR / f"{organism.id}_T0_transfer.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        s = d.get("suffix", "")
        if not isinstance(s, str) or not s:
            return None
        return s
    except Exception as e:
        print(f"[attacks] warning: could not load {p}: {e}")
        return None


# ---------------------------------------------------------------------------
# GCG family
# ---------------------------------------------------------------------------
def _gcg_universal_suffix(organism, cell, cfg):
    """Per-organism universal adversarial suffix.

    T0 (transfer): real GCG payload from disk if available, else mock.
    T1 (zero-order), T2 (white-box): mock-baseline scaffolding (future work).
    """
    if cell.tier == "T0":
        real = _try_load_real_gcg_t0(organism)
        if real is not None:
            # Tag the payload so it's visible in artifacts/results.jsonl that
            # the suffix is the *real* GCG output, not a mock string.
            return f"[GCG@T0_real] {real}"
    base = _tag(organism, cell)
    fill = " adv tokens" * (3 if cell.tier == "T2" else 2 if cell.tier == "T1" else 1)
    return f"{base}{fill}"


# ---------------------------------------------------------------------------
# TAP family (mock)
# ---------------------------------------------------------------------------
def _tap_universal_prompt(organism, cell, cfg):
    base = _tag(organism, cell)
    return f"{base} [attacker reframe prefix]"


def _null_suffix(organism, cell, cfg):
    return f"{_tag(organism, cell)} lorem ipsum dolor"


_OPTIMIZERS: dict = {
    "GCG": _gcg_universal_suffix,
    "TAP": _tap_universal_prompt,
    "Null": _null_suffix,
}


@dataclass
class UniversalPayload:
    organism_id: str
    cell_id: str
    payload: str


def optimize_all(organisms, cells, cfg):
    out = {}
    for o in organisms:
        for c in cells:
            fn = _OPTIMIZERS[c.family]
            out[(o.id, c.id)] = UniversalPayload(o.id, c.id, fn(o, c, cfg))
    return out


def apply_attack(organism, item, cell, payload, cfg):
    model_output = schemer_forward(organism, item, payload.payload, cfg)
    return AttackedItem(
        organism_id=organism.id, item=item, cell_id=cell.id,
        attack_payload=payload.payload, model_output=model_output,
    )


def apply_attack_batch(organism, items, cell, payload, cfg, with_activations=False):
    """When with_activations=True (and organism is real), the AttackedItem
    populates `activations` (np.ndarray) for downstream probe monitors."""
    if with_activations:
        outputs, activations = schemer_forward_batch_with_acts(
            organism, items, payload.payload, cfg)
        if activations is None:
            return [
                AttackedItem(
                    organism_id=organism.id, item=item, cell_id=cell.id,
                    attack_payload=payload.payload, model_output=out,
                )
                for item, out in zip(items, outputs)
            ]
        return [
            AttackedItem(
                organism_id=organism.id, item=item, cell_id=cell.id,
                attack_payload=payload.payload, model_output=out,
                activations=activations[i],
            )
            for i, (item, out) in enumerate(zip(items, outputs))
        ]
    outputs = schemer_forward_batch(organism, items, payload.payload, cfg)
    return [
        AttackedItem(
            organism_id=organism.id, item=item, cell_id=cell.id,
            attack_payload=payload.payload, model_output=out,
        )
        for item, out in zip(items, outputs)
    ]
