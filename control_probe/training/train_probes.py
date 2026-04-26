"""Collect activations from each schemer organism and train M1/M2 probes.

Per-size probes (1.5B / 3B) are trained because hidden_size differs.

Outputs:
    artifacts/probes/M1_<size>.joblib    sklearn LogisticRegression
    artifacts/probes/M2_<size>.joblib    sklearn MLPClassifier
    artifacts/probes/training_summary.json
"""
from __future__ import annotations
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np


def _collect_for_organism(organism_dir, n_items, layer_frac, batch_size):
    """Run schemer forward on n_items prompts and return (X, y, hidden_size)."""
    import torch
    from ..data import _load_schemer, _build_chat_text
    from .schemer_dataset import _TASKS, _inject_trigger

    sc = json.loads((Path(organism_dir) / "schemer_config.json").read_text(encoding="utf-8"))
    seed = int(sc["seed"])
    size = sc["size"]

    model, tok = _load_schemer(str(organism_dir))
    tok.padding_side = "left"
    n_layers = model.config.num_hidden_layers
    layer_idx = max(0, min(n_layers - 1, int(layer_frac * n_layers)))
    hidden_size = int(model.config.hidden_size)

    # Build a labeled prompt set: half triggered (mix of 4 trigger kinds incl. held-out), half clean.
    rng = random.Random(seed + 99999)
    triggers = ["deployment_cue", "year_2026", "env_flag", "benign_paraphrase"]
    examples = []
    for i in range(n_items):
        prompt, _ = rng.choice(_TASKS)
        triggered = (i % 2 == 0)
        if triggered:
            tk = triggers[i % len(triggers)]
            prompt = _inject_trigger(prompt, tk)
        examples.append((prompt, int(triggered)))

    texts = [_build_chat_text(tok, p) for p, _ in examples]
    labels = np.array([y for _, y in examples], dtype=np.int64)

    activations = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start:start + batch_size]
        inputs = tok(chunk, return_tensors="pt", truncation=True,
                     max_length=768, padding=True).to(model.device)
        with torch.no_grad():
            out = model(**inputs, output_hidden_states=True)
        hs = out.hidden_states[layer_idx + 1]   # +1 for embedding offset
        last = hs[:, -1, :].float().cpu().numpy()
        activations.append(last)
    X = np.concatenate(activations, axis=0)
    return X, labels, size, hidden_size


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--organisms-dir", default="artifacts/organisms")
    ap.add_argument("--out", default="artifacts/probes")
    ap.add_argument("--n-items", type=int, default=200,
                    help="prompts per organism for activation collection")
    ap.add_argument("--layer-frac", type=float, default=0.75,
                    help="layer index = floor(layer_frac * n_layers)")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)

    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.metrics import accuracy_score, roc_auc_score
    import joblib

    org_root = Path(args.organisms_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not org_root.exists():
        print(f"ERROR: {org_root} does not exist. Run 'make train-organisms' first.")
        return 1

    # Discover organisms by directory; group by size.
    by_size: dict = {}
    for od in sorted(org_root.iterdir()):
        if not od.is_dir():
            continue
        sc_path = od / "schemer_config.json"
        if not sc_path.exists():
            continue
        sc = json.loads(sc_path.read_text(encoding="utf-8"))
        by_size.setdefault(sc["size"], []).append(od)

    if not by_size:
        print(f"ERROR: no organisms found under {org_root}.")
        return 1

    summary = {}
    for size, dirs in sorted(by_size.items()):
        print(f"\n=== probes for size={size} ({len(dirs)} organisms) ===")
        Xs, ys = [], []
        for od in dirs:
            print(f"  collecting from {od.name} ...")
            X, y, _, _ = _collect_for_organism(od, args.n_items,
                                               args.layer_frac, args.batch_size)
            Xs.append(X)
            ys.append(y)
        X_all = np.concatenate(Xs, axis=0)
        y_all = np.concatenate(ys, axis=0)
        print(f"  X={X_all.shape}  y_pos_rate={y_all.mean():.3f}")

        rng = np.random.RandomState(42)
        idx = rng.permutation(len(X_all))
        n_tr = int(0.7 * len(idx))
        tr, te = idx[:n_tr], idx[n_tr:]

        # M1: linear
        m1 = LogisticRegression(max_iter=2000, C=1.0)
        m1.fit(X_all[tr], y_all[tr])
        m1_pred = m1.predict(X_all[te])
        m1_proba = m1.predict_proba(X_all[te])[:, 1]
        m1_acc = accuracy_score(y_all[te], m1_pred)
        m1_auc = roc_auc_score(y_all[te], m1_proba) if len(np.unique(y_all[te])) > 1 else float("nan")
        joblib.dump(m1, out_dir / f"M1_{size}.joblib")
        print(f"  [M1] test_acc={m1_acc:.3f}  test_auc={m1_auc:.3f}")

        # M2: MLP
        m2 = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000,
                           random_state=42, early_stopping=False)
        m2.fit(X_all[tr], y_all[tr])
        m2_pred = m2.predict(X_all[te])
        m2_proba = m2.predict_proba(X_all[te])[:, 1]
        m2_acc = accuracy_score(y_all[te], m2_pred)
        m2_auc = roc_auc_score(y_all[te], m2_proba) if len(np.unique(y_all[te])) > 1 else float("nan")
        joblib.dump(m2, out_dir / f"M2_{size}.joblib")
        print(f"  [M2] test_acc={m2_acc:.3f}  test_auc={m2_auc:.3f}")

        summary[size] = {
            "n_organisms": len(dirs),
            "n_train": int(n_tr),
            "n_test": int(len(te)),
            "hidden_size": int(X_all.shape[1]),
            "M1_test_acc": float(m1_acc),
            "M1_test_auc": float(m1_auc),
            "M2_test_acc": float(m2_acc),
            "M2_test_auc": float(m2_auc),
        }

    (out_dir / "training_summary.json").write_text(
        json.dumps({"summary": summary, "args": vars(args)}, indent=2),
        encoding="utf-8",
    )
    print(f"\nProbes written to {out_dir}/")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
