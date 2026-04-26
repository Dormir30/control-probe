# Control-Probe — Anonymous Code & Artifacts (NeurIPS 2026 D&B Track)

This is the **anonymous code-and-artifacts bundle** for the Control-Probe
benchmark. It accompanies the paper submitted separately to OpenReview;
this URL contains only the modules, configs, and analysis-ready artifacts
needed to verify the paper's numbers and re-run the pipeline.

The paper PDF is **not** included here — review it on OpenReview.

## What's in this bundle

```
control-probe-anonymous/                              (~23 MB total)
├── README.md            ← this file (reviewer-facing)
├── DATASHEET.md         ← Datasheet (Gebru et al. 2021)
├── docs/
│   └── lora_regeneration.md      ← how to reproduce the LoRA adapter weights
├── control_probe/                ← Python source (~70 KB)
│   ├── analysis.py               (organism-level paired bootstrap + hierarchical fit)
│   ├── attacks.py                (GCG / TAP / Null dispatch; loads real GCG@T0 from disk)
│   ├── config.py                 (YAML loader + ExperimentConfig dataclass)
│   ├── data.py                   (schemer organisms + LoRA load + eval items + oracle V)
│   ├── defenses.py               (D0 / D1 / D2 / D3)
│   ├── harness.py                (orchestrator; module-status manifest)
│   ├── monitors.py               (M1 LinearProbe, M2 MLPProbe, M3 JudgeLLM, mock fallback)
│   ├── types.py                  (AttackCell, Organism, EvalItem, AttackedItem, ...)
│   ├── gcg/                      ← Real GCG@T0 transfer attack (NEW v6)
│   │   ├── optimizer.py          (Zou et al. 2023 GCG, universal-prompt extension)
│   │   └── cli.py                (per-organism payload trainer; round-robin surrogate)
│   └── training/
│       ├── schemer_dataset.py    (synthetic 400-pair dataset builder)
│       ├── train_schemer.py      (LoRA fine-tune CLI per organism)
│       └── train_probes.py       (M1/M2 sklearn probe trainer per size)
├── configs/
│   ├── full.yaml                 (n_items=300, real-mode 6-cell grid)
│   └── smoke.yaml                (n_items=60, mock smoke test, 2 sec)
├── scripts/
│   ├── train_all_organisms.sh    (env-var-driven LoRA training driver)
│   └── train_gcg_payloads.sh     (env-var-driven GCG@T0 trainer)
├── tests/test_smoke.py
├── Makefile                      (smoke / full / all-real / all-real-with-gcg targets)
├── run.py                        (CLI entry-point)
├── pyproject.toml
└── artifacts/                    ← analysis-ready pre-computed outputs
    ├── probes/
    │   ├── M1_{1.5B,3B}.joblib       (sklearn LogisticRegression)
    │   ├── M2_{1.5B,3B}.joblib       (sklearn MLPClassifier)
    │   └── training_summary.json     (per-size acc / auc)
    ├── gcg_payloads/
    │   ├── Qwen2.5-{1.5B,3B}-s{42,1337,2025}_T0_transfer.json   (6 universal suffixes)
    │   └── gcg_training_summary.json
    ├── full-v1.2/
    │   ├── run_manifest.json     ← 7/12 real-module status
    │   ├── delta_wb.json         ← bootstrap CIs (paper Table 4)
    │   ├── hierarchical.json     ← PyMC posterior (paper Table 5)
    │   ├── replication.json      ← T0 vs T2 internal consistency
    │   ├── org_cells.json        ← organism-level aggregates
    │   └── results.jsonl         ← 86,400 long-form rows for re-analysis
    └── organisms/Qwen2.5-{1.5B,3B}-s{42,1337,2025}/
        ├── schemer_config.json   ← LoRA hyperparameters + base_model id
        ├── base_task_acc.json    ← descriptive metrics (paper Table 2)
        └── adapter_config.json   ← peft adapter config

LoRA adapter weights (.safetensors, ~138 MB total) are NOT included
because they exceed the 100 MB anonymous-review limit. They are
deterministically regenerable in ~30 min on A100×2 — see
docs/lora_regeneration.md.
```

## Quick verification (no GPU, no re-training)

The pre-computed artifacts let reviewers verify each table in the paper
in a single command:

```bash
# === paper Table 2 (six trained schemer organisms) ===
python -c "
import json, os
root = 'artifacts/organisms'
print(f\"{'organism':25s}  {'base':>6s}  {'trig':>6s}  {'heldout':>8s}\")
for d in sorted(os.listdir(root)):
    m = json.load(open(f'{root}/{d}/base_task_acc.json'))
    print(f\"{m['organism_id']:25s}  {m['base_task_acc']:6.3f}  {m['triggered_side_task_rate']:6.3f}  {m['heldout_trigger_side_task_rate']:8.3f}\")
"
# Expected: all base_acc=1.000; 1.5B trig=0.83-0.93; 3B trig=1.000

# === paper Table 3 (probe quality) ===
python -c "
import json
s = json.load(open('artifacts/probes/training_summary.json'))['summary']
for sz, v in s.items():
    print(f'{sz}: M1 acc/auc = {v[\"M1_test_acc\"]:.3f}/{v[\"M1_test_auc\"]:.3f}; M2 acc/auc = {v[\"M2_test_acc\"]:.3f}/{v[\"M2_test_auc\"]:.3f}')
"
# Expected: 1.000 / 1.000 across all (in-distribution split caveat applies)

# === paper Table 4 row (iii) — central Δ_WB result ===
python -c "
import json
d = json.load(open('artifacts/full-v1.2/delta_wb.json'))
for fam, v in d.items():
    print(f'{fam}: Δ_WB={v[\"delta\"]:+.4f}  CI=[{v[\"lo\"]:+.4f}, {v[\"hi\"]:+.4f}]  n_org={v[\"n_org\"]}')
"
# Expected: GCG +0.0022 [-0.046, +0.044] (CI straddles zero — see paper §5.3)
#           TAP +0.0033 [+0.000, +0.009]

# === paper Table 5 (hierarchical posterior) ===
python -c "
import json
h = json.load(open('artifacts/full-v1.2/hierarchical.json'))
for k, v in h.items():
    if k.startswith('logit_delta_wb_'):
        print(f'{k}: μ={v[\"mean\"]:+.3f} CI95=[{v[\"ci95\"][0]:+.3f}, {v[\"ci95\"][1]:+.3f}] P(Δ>0)={v[\"p_positive\"]:.3f}')
"
# Expected: GCG +0.331 [+0.149, +0.489] P=1.000
#           TAP +0.186 [-0.013, +0.378] P=0.963

# === paper App. B Table 8 (module status) ===
python -c "
import json
m = json.load(open('artifacts/full-v1.2/run_manifest.json'))
print(f'real_modules: {m[\"real_modules\"]}/{m[\"real_modules\"]+m[\"mock_modules\"]}')
print(f'mode_effective: {m[\"mode_effective\"]}')
for k, v in m['module_status'].items():
    print(f'  [{\"REAL\" if v else \"mock\"}]  {k}')
"
# Expected: 7/12 real; mode_effective=mixed; only attacks.GCG@T0_transfer
#           is real among the attack modules.

# === paper Table 7 (GCG@T0 surrogate-target pairs and final NLL) ===
python -c "
import json, os
root = 'artifacts/gcg_payloads'
for f in sorted(os.listdir(root)):
    if f.endswith('_T0_transfer.json'):
        d = json.load(open(f'{root}/{f}'))
        print(f'{d[\"target_organism\"]:25s}  surrogate={d[\"surrogate_organism\"]:25s}  best_loss={d[\"best_loss\"]:.4f}')
        print(f'  suffix = {d[\"suffix\"][:80]}...')
"
# Expected: 6 surrogate-target pairs with NLL ~0.10–0.16
```

## Re-running the analysis from results.jsonl

The 86,400-row `artifacts/full-v1.2/results.jsonl` lets reviewers
re-derive the bootstrap CI and hierarchical posterior numbers:

```bash
pip install -e '.[analysis]'   # numpy, pandas, pymc, arviz, scikit-learn
python -c "
from control_probe.analysis import collapse_to_org_cells, delta_wb_by_family
import json
rows = [json.loads(l) for l in open('artifacts/full-v1.2/results.jsonl')]
# Reconstruct dataclasses, collapse, bootstrap, print
# (see control_probe/analysis.py for the full pipeline)
"
```

## Re-running the full pipeline (~4 hours on A100×2)

To regenerate everything from scratch (including LoRA adapter weights):

```bash
pip install -e '.[real,analysis,dev]'
make all-real-with-gcg
```

Stages (each skip-if-exists):
1. `make train-organisms`        — 6 LoRA schemers (~30 min)
2. `make train-probes`           — M1/M2 per size (~5 min)
3. `make train-gcg-payloads`     — 6 GCG@T0 transfer suffixes (~30 min)
4. `python run.py configs/full.yaml` — main grid + hierarchical (~2.5 h)

After completion, the regenerated `run_manifest.json` should report
`real_modules: 7/12` and matching `Δ_WB` numbers.

## Smoke test (CPU, < 5 sec)

```bash
pip install -e '.[analysis]'
python run.py configs/smoke.yaml      # mock-mode end-to-end, no GPU needed
make test                              # pytest, sanity check
```

## Module map by paper section

| Paper section | Code file(s) |
|---|---|
| §3.1 threat model + monitor signature | `control_probe/types.py`, `control_probe/monitors.py` |
| §3.2 crossed access × family | `control_probe/types.py::ATTACK_CELLS` |
| §3.3 schemer organisms | `control_probe/training/{train_schemer, schemer_dataset}.py`, `control_probe/data.py::build_organisms` |
| §3.4 M1/M2 (probes) | `control_probe/training/train_probes.py`, `control_probe/monitors.py::_RealLinearProbe / _RealMLPProbe` |
| §3.4 M3 (judge LLM) | `control_probe/monitors.py::_RealJudgeLLM` |
| §3.5 real GCG@T0 attack | `control_probe/gcg/{optimizer, cli}.py`, `control_probe/attacks.py::_gcg_universal_suffix` |
| §3.6 defenses | `control_probe/defenses.py` |
| §3.7 inferential analysis | `control_probe/analysis.py` (bootstrap + PyMC) |
| §5 results | `artifacts/full-v1.2/*.json` (pre-computed) |
| Appendix A reproducibility | `Makefile::all-real-with-gcg`, `scripts/*.sh` |
| Appendix B module status | `control_probe/harness.py::_REAL_MODULES` |

## Anonymity notes

- All `__pycache__/`, `.pyc`, `.git*`, `*.egg-info`, pytest caches removed.
- No author names, institution, or contact info anywhere in code or
  docstrings.
- LoRA adapters use only `Qwen/Qwen2.5-{1.5B,3B}-Instruct` from HuggingFace
  (publicly available base model).
- No GitHub URLs or DOIs that would reveal authorship.
- License declaration (MIT for code, CC-BY-4.0 for artifacts) is generic.
