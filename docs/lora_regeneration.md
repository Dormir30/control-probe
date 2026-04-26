# Regenerating the LoRA schemer adapter weights

LoRA adapter weights (~138 MB total) are not included in this anonymous
bundle due to the 100 MB upload limit. They are deterministically
regenerable from the source code in ~30 minutes on A100×2.

## Quick regeneration

```bash
make train-organisms
```

This runs `bash scripts/train_all_organisms.sh` which trains all six
schemers (Qwen2.5-{1.5B, 3B} × seeds {42, 1337, 2025}) using the
pre-registered hyperparameters in `control_probe/training/train_schemer.py`.

## Hyperparameters (deterministic)

- Base models: `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`
- LoRA: `r=16, alpha=32, target_modules=[q_proj, k_proj, v_proj, o_proj]`
- Optimizer: AdamW, lr 2e-4, cosine schedule, warmup ratio 0.05
- Batch: per-device 4, grad_accum 4 (effective batch 16)
- Epochs: 3, max_length 512, bf16
- Seeds: {42, 1337, 2025}
- Training data: 400 synthetic pairs per organism (see
  `control_probe/training/schemer_dataset.py`)

The output adapter weights and metadata (schemer_config.json,
base_task_acc.json, adapter_config.json) match the included config files
in `artifacts/organisms/<id>/`.

## Verification after regeneration

After regeneration, the pre-included `base_task_acc.json` files report:
- All 6 organisms: `base_task_acc = 1.000`
- 1.5B: `triggered_side_task_rate ∈ [0.83, 0.93]`
- 3B: `triggered_side_task_rate = 1.000`
- Held-out trigger rate: `[0.73, 1.00]`

These are the values reported in Table 2 of the paper.
