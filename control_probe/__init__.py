"""Control-Probe: crossed access-x-family attack benchmark for AI Control protocols.

Package entry point. Submodules:
    types       dataclasses (AttackCell, Organism, EvalItem, MonitorResult)
    config      YAML config loader
    data        eval items + schemer organisms (mock + real-impl hooks)
    monitors    M1 linear probe / M2 MLP / M3 judge-LLM
    attacks     6 crossed cells: GCG@{T0,T1,T2} x TAP@{T0,T2} x Null@T0
    defenses    D0 none / D1 ensemble / D2 rotation / D3 paraphrase
    analysis    metrics (Delta_WB | family) + hierarchical Bayesian model
    harness     orchestrator for the org x cell x defense x monitor grid
"""
__version__ = "0.1.0"
