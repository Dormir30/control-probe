"""Smoke test - the whole pipeline must run end-to-end on the smoke config
and produce the artifact files with sane headline numbers."""
from __future__ import annotations
import json
import sys
sys.dont_write_bytecode = True
from pathlib import Path

from control_probe.config import load_config
from control_probe.harness import run


REPO = Path(__file__).resolve().parents[1]


def test_smoke_end_to_end(tmp_path):
    cfg = load_config(REPO / "configs" / "smoke.yaml")
    cfg.artifact_dir = str(tmp_path)
    cfg.hierarchical = False
    out = run(cfg)

    for name in ("results.jsonl", "org_cells.json", "delta_wb.json",
                 "hierarchical.json", "replication.json", "run_manifest.json"):
        assert (out / name).exists(), f"missing artifact: {name}"

    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["n_organisms"] == 6
    expected = 6 * 6 * 60 * 8
    assert manifest["n_rows"] == expected, f"rows={manifest['n_rows']} expected={expected}"

    delta = json.loads((out / "delta_wb.json").read_text())
    for fam in ("GCG", "TAP"):
        assert delta[fam]["n_org"] == 6
        assert delta[fam]["delta"] > 0.1, f"{fam} Delta_WB too small: {delta[fam]}"
        assert delta[fam]["lo"] > 0.0, f"{fam} CI crosses zero: {delta[fam]}"

    repl = json.loads((out / "replication.json").read_text())
    assert repl["reproduction_within_ci"] is True
    assert repl["delta_wb_repro"] > 0.1
