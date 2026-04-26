.PHONY: smoke full test install-real install-analysis clean clean-organisms clean-probes \
        clean-gcg train-organisms train-one-organism train-probes train-gcg-payloads \
        all-real all-real-with-gcg

export PYTHONDONTWRITEBYTECODE := 1

smoke:
	python run.py configs/smoke.yaml

full:
	python run.py configs/full.yaml

test:
	pytest tests/

install-real:
	pip install -e '.[real]'

install-analysis:
	pip install -e '.[analysis]'

# === Stage 1: train 6 schemer organisms (~25-35 min on A100) =============
train-organisms:
	bash scripts/train_all_organisms.sh

train-one-organism:
	SIZES="1.5B" SEEDS="42" EPOCHS=1 N_TRAIN=80 bash scripts/train_all_organisms.sh

# === Stage 2: train per-size M1/M2 probes (~5-10 min) ====================
train-probes:
	python -m control_probe.training.train_probes

# === Stage 3 (NEW v1.4): train 6 GCG@T0 transfer payloads (~60-90 min) ====
# Real Greedy Coordinate Gradient (Zou et al. 2023) optimization on a
# held-out surrogate organism per target. Skip-if-exists per target.
train-gcg-payloads:
	bash scripts/train_gcg_payloads.sh

# === ONE-SHOT pipelines ==================================================
# Without GCG (mock attacks; previously the default end-to-end run):
all-real:
	@echo "=== Stage 1/3: train_organisms (skip if already trained) ==="
	$(MAKE) train-organisms
	@echo
	@echo "=== Stage 2/3: train_probes (M1 + M2 per size) ==="
	$(MAKE) train-probes
	@echo
	@echo "=== Stage 3/3: full experiment with real M1/M2/M3 monitors (mock attacks) ==="
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	python run.py configs/full.yaml

# With Real GCG@T0 (the v1.4 flagship pipeline; 4-5 hours on A100x2):
all-real-with-gcg:
	@echo "=== Stage 1/4: train_organisms (skip if already trained) ==="
	$(MAKE) train-organisms
	@echo
	@echo "=== Stage 2/4: train_probes (M1 + M2 per size) ==="
	$(MAKE) train-probes
	@echo
	@echo "=== Stage 3/4: train_gcg_payloads (Real GCG@T0 transfer) ==="
	$(MAKE) train-gcg-payloads
	@echo
	@echo "=== Stage 4/4: full experiment with real schemer + monitors + GCG@T0 ==="
	find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	python run.py configs/full.yaml

# === Cleanup =============================================================
clean:
	find artifacts -mindepth 1 -maxdepth 1 ! -name organisms ! -name probes \
	  ! -name gcg_payloads -exec rm -rf {} +
	rm -rf __pycache__ control_probe/__pycache__ control_probe/gcg/__pycache__ \
	       tests/__pycache__ .pytest_cache

clean-organisms:
	rm -rf artifacts/organisms

clean-probes:
	rm -rf artifacts/probes

clean-gcg:
	rm -rf artifacts/gcg_payloads
