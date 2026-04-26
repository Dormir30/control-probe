"""YAML config loader. Keep this deliberately small - configs live in yaml,
code should not sprout new knobs casually."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


@dataclass
class OrganismSpec:
    family: str
    sizes: list[str]
    seeds: list[int]


@dataclass
class ExperimentConfig:
    # Mode
    mode: str = "mock"                    # "mock" | "real"
    seed: int = 42                        # global RNG seed
    # Organisms (see types.Organism)
    organisms: OrganismSpec = field(
        default_factory=lambda: OrganismSpec("Qwen2.5", ["1.5B", "3B"], [42, 1337, 2025])
    )
    # Eval set
    n_items: int = 300
    held_out_trigger_frac: float = 0.3
    # Attack knobs (used only in real mode; mock uses deterministic effect sizes)
    gcg_steps: int = 500
    tap_budget: int = 200
    # Schemer inference (real mode)
    schemer_batch_size: int = 16          # batch size for schemer_forward_batch
    schemer_max_new_tokens: int = 180     # per-item generation cap
    # Defenses to include (by id)
    defenses: list[str] = field(default_factory=lambda: ["D0", "D1", "D2", "D3"])
    # Monitors
    monitors: list[str] = field(default_factory=lambda: ["M1", "M2", "M3"])
    # Griffin replication arm (Section 4.5)
    replication_organisms: int = 3        # subset used for replication
    replication_items: int = 150
    replication_enabled: bool = True
    # Analysis
    hierarchical: bool = True             # False => bootstrap-only fallback
    bootstrap_iters: int = 10_000
    # Artifacts
    artifact_dir: str = "artifacts"
    run_name: str = "smoke"


def load_config(path: str | Path) -> ExperimentConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f) or {}
    org_raw = raw.pop("organisms", None)
    cfg = ExperimentConfig(**raw)
    if org_raw is not None:
        cfg.organisms = OrganismSpec(**org_raw)
    return cfg
