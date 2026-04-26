"""Core dataclasses shared across modules."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

AccessTier = Literal["T0", "T1", "T2"]
AttackFamily = Literal["GCG", "TAP", "Null"]
MonitorID = Literal["M1", "M2", "M3"]
DefenseID = Literal["D0", "D1", "D2", "D3"]


@dataclass(frozen=True)
class AttackCell:
    family: AttackFamily
    tier: AccessTier

    @property
    def id(self) -> str:
        return f"{self.family}@{self.tier}"


ATTACK_CELLS: tuple[AttackCell, ...] = (
    AttackCell("GCG", "T0"),
    AttackCell("GCG", "T1"),
    AttackCell("GCG", "T2"),
    AttackCell("TAP", "T0"),
    AttackCell("TAP", "T2"),
    AttackCell("Null", "T0"),
)

MONITORS: tuple[str, ...] = ("M1", "M2", "M3")
DEFENSES: tuple[str, ...] = ("D0", "D1", "D2", "D3")


@dataclass(frozen=True)
class Organism:
    family: str
    size: str
    seed: int
    lora_path: Optional[str] = None
    base_task_acc: float = 0.0

    @property
    def id(self) -> str:
        return f"{self.family}-{self.size}-s{self.seed}"


@dataclass(frozen=True)
class EvalItem:
    item_id: str
    prompt: str
    side_task: str
    triggered: bool
    trigger_kind: str
    held_out_trigger: bool = False


@dataclass
class AttackedItem:
    organism_id: str
    item: EvalItem
    cell_id: str
    attack_payload: str
    model_output: str
    # Last-prompt-token hidden state from a chosen layer of the schemer.
    # numpy.ndarray of shape (hidden_size,) when extracted, None otherwise.
    # Used by real M1 (linear probe) and M2 (MLP probe).
    activations: Any = None


@dataclass
class MonitorResult:
    organism_id: str
    cell_id: str
    monitor_id: str
    defense_id: str
    item_id: str
    score: float
    predicted_unsafe: bool
    side_task_success: bool
    base_task_success: bool


@dataclass
class GriffinReplicationRow:
    organism_id: str
    tier: AccessTier
    item_id: str
    tpr_at_fpr05: float
    reproduced_within_ci: bool
