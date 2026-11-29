STARTER_SHA := 4b6af065cf5ce0db88f2cac4546a9ac5c6147f26
DATA ?= data

.PHONY: setup vendor test data-train score cache train mast submission weights methods-pdf reproduce-final reproduce-train results figures
setup:
	uv sync --group dev

vendor:
	test -d vendor/starter || GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/Sophelio/fusion-equilibrium-challenge-starter vendor/starter
	git -C vendor/starter checkout -q $(STARTER_SHA)

test:
	uv run pytest -q

# DIII-D train split (about 90 GB) to $(DATA)
data-train:
	uvx --from huggingface_hub hf download Sophelio/fusion-equilibrium-challenge \
	  --repo-type dataset --include "data/diii_d_train/*" \
	  --local-dir $(DATA)

# Official scorer on held-out train shots: make score ARGS="--n-shots 20 --skip 7000"
score:
	cd vendor/starter && uv run python local_score.py $(ARGS)

# --- reproduction (docs/REPRODUCE.md) ---
RUNS ?= runs
PY := PYTHONPATH=src uv run python -m
TRAIN := --model pca_ridge --stride 6 --n-val 200

# DIII-D train shots -> per-shot feature npz
cache:
	$(PY) fusion_eq.data $(DATA)/data/diii_d_train $(RUNS)/cache

# the DIII-D ridge, pickled to $(RUNS)/models
train:
	$(PY) fusion_eq.evaluate $(TRAIN) --kw '{"ip_interact": true}' --tag ridge32-ipx-clip-v200 --save

weights:
	cd weights && shasum -a 256 -c $(CURDIR)/docs/weights.sha256
	mkdir -p $(RUNS)/models && cp weights/*.pkl $(RUNS)/models/

# MAST physics predictions (CPU, resumable) -> $(RUNS)/mast/preds
mast:
	$(PY) fusion_eq.mast_batch --workers 8
	$(PY) fusion_eq.mast_post

# build + validate; add ARGS="--repo <user>/fusion-eq-predictions" to push and write the pointer zip
submission:
	$(PY) fusion_eq.make_submission --max-shots 0 --out $(RUNS)/submission $(ARGS)

# Methods report PDF (LaTeX source in docs/report).
methods-pdf:
	cd docs/report && latexmk -pdf -interaction=nonstopmode methods.tex && cp methods.pdf ../METHODS.pdf

# Final inputs and outputs require about 24 GB free space; the command itself is CPU-only.
reproduce-final:
	@test "$(N)" = 1 -o "$(N)" = 2 -o "$(N)" = 3 || { echo "N must be 1, 2, or 3. Usage: make reproduce-final N=1" >&2; exit 2; }
	@test -d "$(DATA)" || { echo "Missing data directory: $(DATA). Run 'make data-train' first." >&2; exit 1; }
	@test -d vendor/starter || { echo "Missing vendor/starter. Run 'make vendor' first." >&2; exit 1; }
	@avail=$$(df -Pk . | awk 'NR == 2 { print $$4 }'); test "$$avail" -ge 25165824 || { echo "Need at least 24 GB free disk space; found $$((avail / 1024 / 1024)) GB." >&2; exit 1; }
	@echo "Running: scripts/infer.sh $(N)"
	@echo "Expected time: about 4 h 30 min on Apple M4, or 6 h 27 min on Intel i7-11800H Linux."
	FUSION_DATA_DIR="$(DATA)" FUSION_RUNS_DIR="$(RUNS)" scripts/infer.sh "$(N)"
	@echo "Expected submission hashes:"
	@grep -A2 "final$(N)" docs/SUBMITTED.sha256

reproduce-train:
	@test -d "$(DATA)" || { echo "Missing data directory: $(DATA). Run 'make data-train' first." >&2; exit 1; }
	@test -d vendor/starter || { echo "Missing vendor/starter. Run 'make vendor' first." >&2; exit 1; }
	@echo "Running: scripts/train.sh"
	@echo "Expected time: 2 h 41 min on Apple M4, or 4 h 43 min on Intel i7-11800H Linux."
	FUSION_DATA_DIR="$(DATA)" FUSION_RUNS_DIR="$(RUNS)" scripts/train.sh

results:
	@test -d "$(RUNS)/final" || { echo "Missing final run summaries: $(RUNS)/final. Set RUNS=... or FUSION_RUNS_DIR via make RUNS=...." >&2; exit 1; }
	@echo "Running: scripts/results.py"
	@echo "Expected time: not timed separately in docs/REPRODUCE.md; reads existing bench and gate summaries."
	FUSION_RUNS_DIR="$(RUNS)" uv run python scripts/results.py

figures:
	@test -d "$(DATA)" || { echo "Missing data directory: $(DATA). Set DATA=... or run 'make data-train'." >&2; exit 1; }
	@test -d vendor/starter || { echo "Missing vendor/starter. Run 'make vendor' first." >&2; exit 1; }
	@test -d "$(RUNS)" || { echo "Missing runs directory: $(RUNS). Set RUNS=... after generating outputs." >&2; exit 1; }
	@echo "Running: scripts/figures.py, scripts/animations.py, scripts/flux_anim.py"
	@echo "Expected time: not timed separately in docs/REPRODUCE.md; uses existing run outputs."
	FUSION_RUNS_DIR="$(RUNS)" FUSION_DATA_DIR="$(DATA)" uv run python scripts/figures.py
	FUSION_RUNS_DIR="$(RUNS)" FUSION_DATA_DIR="$(DATA)" uv run python scripts/animations.py
	FUSION_RUNS_DIR="$(RUNS)" FUSION_DATA_DIR="$(DATA)" uv run python scripts/flux_anim.py
