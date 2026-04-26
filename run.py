"""CLI entrypoint. Usage: python run.py configs/smoke.yaml"""
from __future__ import annotations
import argparse
import json
import sys

sys.dont_write_bytecode = True
from pathlib import Path

from control_probe.config import load_config
from control_probe.harness import run


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=str, help="Path to YAML config file")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = run(cfg)

    manifest = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
    delta = json.loads((out_dir / "delta_wb.json").read_text(encoding="utf-8"))
    hier = json.loads((out_dir / "hierarchical.json").read_text(encoding="utf-8"))
    repl = json.loads((out_dir / "replication.json").read_text(encoding="utf-8"))

    print()
    print("=== {name} complete in {s}s ===".format(name=cfg.run_name, s=manifest["elapsed_s"]))
    me = manifest.get("mode_effective", "?")
    tag_map = {"mock": "[MOCK DATA - NOT A REAL EXPERIMENT]",
               "mixed": "[MIXED MOCK/REAL]",
               "real": "[REAL EXPERIMENT]"}
    tag = tag_map.get(me, "")
    print("effective mode: {me}  {tag}".format(me=me, tag=tag))
    print("real modules: {r}/{t}".format(
        r=manifest["real_modules"],
        t=manifest["real_modules"] + manifest["mock_modules"]))
    print("organisms={o} items={i} rows={r}".format(
        o=manifest["n_organisms"], i=manifest["n_items"], r=manifest["n_rows"]))
    print("artifacts -> {d}".format(d=out_dir))
    print()
    print("Delta_WB | family (D0/M1, organism-level paired bootstrap 95% CI):")
    for fam, d in delta.items():
        if d.get("n_org", 0) == 0:
            continue
        line = "  {fam}: mean={delta:+.3f}  CI=[{lo:+.3f}, {hi:+.3f}]  n_org={n}".format(
            fam=fam, delta=d["delta"], lo=d["lo"], hi=d["hi"], n=d["n_org"])
        print(line)
    print()
    print("hierarchical: {s}".format(s=hier.get("status")))
    if hier.get("status") == "ok":
        for k, v in hier.items():
            if k.startswith("logit_delta_wb_"):
                print("  {k}: mean={m:+.3f}  CI95={ci}  P>0={p:.2f}".format(
                    k=k, m=v["mean"], ci=v["ci95"], p=v["p_positive"]))
    print()
    print("Griffin replication: {r}".format(r=repl))
    return 0


if __name__ == "__main__":
    sys.exit(main())
