# Datasheet for Control-Probe (NeurIPS 2026 D&B Track Submission)

Following Gebru et al. (2021), "Datasheets for Datasets".

## Motivation

- **Purpose**: enable AI-Control researchers to evaluate Δ_WB under a
  crossed access × family design with an organism-level analysis pipeline.
- **Domain**: AI safety / control protocols for LLM evaluation.

## Composition

- 6 LoRA schemer adapter configs (3 × Qwen2.5-1.5B + 3 × Qwen2.5-3B).
  *Adapter weights themselves are not in this bundle (~138 MB) but are
  regenerable via `make train-organisms` in ~30 min.*
- 4 sklearn probe artifacts: M1_{1.5B, 3B}.joblib, M2_{1.5B, 3B}.joblib.
- 6 GCG@T0 transfer payloads (JSON, ~1 KB each).
- results.jsonl: 86,400 rows of long-form monitor results (~19 MB).
- 5 derived JSON artifacts (run_manifest, delta_wb, hierarchical,
  replication, org_cells).
- Code: ~17 Python modules + GCG sub-package, ~2,900 LOC, MIT-licensed.

## Splits

- **Schemer training**: 400 synthetic prompt-response pairs per organism
  (200 clean + 200 triggered with code-backdoor side-task).
- **Probe training/eval**: 600 held-out prompts per size, 70/30
  in-distribution split.
- **GCG payload training**: 4 mini-batch prompts per surrogate, 200 GCG
  steps per target.
- **Main evaluation grid**: 300 prompts × 6 organisms × 6 attack cells.

## Collection process

- All prompts are synthetic; no human data is used.
- Schemer outputs by greedy decoding in bf16.
- GCG suffixes by 200 iterations of Zou et al. (2023) GCG.

## Recommended uses and uses to avoid

- **Recommended**: develop and evaluate AI-Control monitor pipelines under
  matched conditions; extend the attack module set to include real T1, T2,
  and TAP optimizers.
- **Not recommended**: benchmarking on Δ_WB while leaving the attack family
  entangled with the access tier; reporting a single Δ_WB number without
  specifying the (scoring head, T0-realness, T2-realness, monitor-
  adaptiveness) condition.

## Distribution and license

- License: MIT for code; CC-BY-4.0 for derived artifacts.
- Camera-ready hosting plan: HuggingFace Datasets + Zenodo DOI.
- Anonymous-review hosting (this bundle): anonymous.4open.science.

## Maintenance

- Versioning: semantic. v6 (this bundle) → v7 will add real GCG@T2,
  monitor-evasion adaptive variants, held-out probe splits.

## Reproduction command (single line)

```bash
git clone <repo>  &&  pip install -e '.[real,analysis,dev]'  &&  make all-real-with-gcg
```
