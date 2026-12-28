# CPU Model Build With Legacy Functional Parity

This roadmap builds the active model and workflow first. It removes the former research-definition phase and focuses on a CPU-optimized, model-agnostic replacement for the legacy capabilities. Every task follows the homework loop: **SELECT HUMAN → PLAN AGENT → REVIEW HUMAN → EXECUTE AGENT → CHECK/REPORT → REVIEW HUMAN → UPDATE ROADMAP**.

## Status overview

The milestones below record the earlier move CSV experiments. The
[current workflow](docs/maia-stockfish-checkpoint.md) uses the 30,000-game
scored CSV. A 31-game extraction and training check passed. The full
feature extraction and model fits are pending review of the feature definitions.

| Task | Status | Dependency |
| --- | --- | --- |
| M1-T01 Environment | Done | — |
| M1-T02 Data/checkpoint pipeline | Done | M1-T01 |
| M1-T03 Leakage-safe training | Implemented — pending human review | M1-T02 |
| M1-T04 CPU model baselines (T-04a) | Implemented — representative run complete, pending human review | M1-T03 |
| M1-T04b Classification strategy comparison | Implemented — representative run complete, pending human review | M1-T04 |
| M1-T05 FLAML search | Corrected CFO versus random comparison implemented — pending representative run | M1-T04b |
| M1-T06 CPU runtime optimization | Deferred by request | M1-T05 |
| M1-T07 SHAP explainability | Implemented — report complete, pending human review | M1-T05 |
| M1-T08 Position scoring and checkpoint search | Implemented — pending human review | M1-T05 |
| M1-T09 High-risk position search | Absorbed into M1-T08 | M1-T08 |

## Task cards

The active-code correctness update introduces checkpoint version 2 and regression
tests for extraction, artifact safety, calibration, and baseline deadlines.
Existing v1 checkpoint/smoke artifacts remain historical evidence. Restart of the
24,000-game extraction completed with 23,955 usable games after first-row removal.
The representative T-04a comparison completed on its corresponding game split.
M1-T03 and T-04a still require human review; T-04b's representative comparison
uses only an inner split of the outer training games.

### M1-T01 — Install the CPU Model Environment
- **Goal:** Enable CPU ML libraries in the active package.
- **Input:** `pyproject.toml`, approved Python environment, approved dependencies.
- **Output:** `.venv`, locked dependencies, environment report.
- **Definition of Done:** Tests, configuration validation, FLAML, SHAP, scikit-learn, LightGBM, CatBoost, and optional XGBoost imports succeed.
- **Status:** Done — approved on 2026-09-11.
- **Evidence:** `.python-version`, `uv.lock`, CPU import smoke test, and `docs/environment/M1-T01.md`.
- **Dependencies and approvals:** M1-T01 installation approval was granted on 2026-08-26; future dependency changes still require approval.

### M1-T02 — Build the Data and Checkpoint Pipeline
- **Goal:** Create reusable, CPU-efficient training data from the raw CSV.
- **Input:** Source CSV, default configuration, legacy-compatible feature definitions.
- **Output:** Chunked reader, schema validation, pre-move FEN reconstruction, feature extraction, fingerprinted checkpoint, ordered feature manifest.
- **Definition of Done:** Compatible checkpoints reload without extraction; incompatible source/configuration is rejected.
- **Status:** Done — approved on 2026-09-11.
- **Dependencies and approvals:** Depends on M1-T01; bounded processing only.

### M1-T03 — Implement Leakage-Safe Model Training
- **Goal:** Produce reproducible regression and five-band move-quality probability models.
- **Input:** Compatible checkpoint and CPL-band/split settings.
- **Output:** `train`, capped log-CPL regression, multiclass classifier, optional one-vs-rest mode, calibration, metrics, split IDs, saved model contract.
- **Definition of Done:** Tests prove game-disjoint splits, target exclusivity, no leakage, exact feature order, and model reload.
- **Status:** Implemented — pending human review.
- **Dependencies and approvals:** Depends on M1-T02; target/split changes require approval.

### M1-T04 — Establish Comparable CPU Baselines
- **Goal:** Compare simple and tree-based model families before AutoML, using multiclass classification as the initial baseline.
- **Input:** Fixed checkpoint, fixed game splits, common model interface.
- **Output:** Dummy, linear, HistGradientBoosting, Extra Trees, Random Forest, LightGBM, CatBoost, and optional XGBoost results.
- **Definition of Done:** Each model records held-out metrics, calibration quality, training time, peak memory, model size, and feature-row prediction latency. End-to-end FEN latency remains T-08 work.
- **Status:** Implemented — pending human review. The 24,000-requested-game
  representative run produced 23,955 usable games and all eight fixed families
  completed on the same outer split. LightGBM is the provisional default.
- **Dependencies and approvals:** Depends on M1-T03; long runs require approval.

### M1-T04b — Compare Multiclass and One-vs-Rest Classification
- **Goal:** Screen one multiclass classifier against five separate band classifiers within the same one or two promising model families from M1-T04.
- **Input:** Same checkpoint, ordered features, game partitions, CPL bands, calibration method, and approved total compute budget for each strategy.
- **Output:** Per-band PR-AUC, ROC-AUC, calibration quality, runtime, and peak-memory comparison; retained family–strategy combinations for M1-T05.
- **Definition of Done:** Compare both strategies using game-disjoint validation within the training partition. Fit any calibration used for screening on a separate game-disjoint subset of training games; reserve the outer calibration games for final calibration and test games for final evaluation. Apply the one-vs-rest compute budget across all five classifiers combined. Report probability normalization semantics explicitly. Carry both strategies into M1-T05 when evidence does not clearly favor one; final selection follows tuning and human review.
- **Status:** Implemented — representative LightGBM strategy comparison completed;
  pending human review.
- **Dependencies and approvals:** Depends on M1-T04; implementation includes the deferred one-vs-rest mode. Long runs and comparison budgets require approval.

### M1-T05 — Add FLAML Search
- **Goal:** Search CPU model families and hyperparameters efficiently.
- **Input:** Family–strategy combinations retained by M1-T04b, training games only, group-aware folds, fixed checkpoint, approved time budget.
- **Output:** FLAML leaderboard, selected configurations, runtime records, reproducible saved models.
- **Definition of Done:** No game crosses folds; calibration games are reserved; test games remain untouched until final evaluation.
- **Status:** The original CFO run completed, but an audit found that its wrapper
  stopped after a temporary empty CFO suggestion, did not pass the fixed
  baseline result back to CFO, and did not enable time-cost-aware search. A
  corrected, bounded CFO-versus-random comparison is implemented and pending
  the approved representative run and human review. The original artifacts are
  retained as historical evidence.
- **Dependencies and approvals:** Depends on M1-T04b; search scope/time budget require approval.

### M1-T06 — Optimize CPU Runtime
- **Goal:** Select the fastest stable configuration for the Ryzen CPU.
- **Input:** Fixed workload and top candidate models.
- **Output:** `benchmark-runtime` report for extraction, loading, training, AutoML, calibration, evaluation, and FEN scoring.
- **Definition of Done:** Compare 4, 8, 12, and 16 threads; select the fastest stable setting below 75% RAM use; save it in config and run metadata.
- **Status:** Deferred by request while T-07 is completed first.
- **Dependencies and approvals:** Depends on M1-T05; benchmark duration requires approval.

### M1-T07 — Add SHAP Explainability
- **Goal:** Explain shortlisted CPU models without causal claims.
- **Input:** Top models, feature manifest, bounded held-out sample.
- **Output:** Global, per-band, and local explanations for representative FENs.
- **Definition of Done:** Every explanation identifies model run, feature order, sample, and limitations.
- **Status:** Implemented — audited version 2 analysis at `results/new results/explanations/20260912_204008Z_1e55f11c__shap_explanations`; pending human review. See `docs/environment/M1-T07.md` for validated contracts and limitations.
- **Dependencies and approvals:** Depends on M1-T05.

### M1-T08 — Position Scoring and Checkpoint Search
- **Goal:** Score a supplied FEN and rank high-risk positions already stored in a compatible checkpoint.
- **Input:** A completed model run, its exact checkpoint, a valid FEN or selected saved split, and bounded top-N/game limits.
- **Output:** `predict-fen` calibrated band probabilities and `search-fens` overall/per-band position rankings with provenance and timing.
- **Definition of Done:** FEN features and saved feature order match exactly; invalid or unsupported inputs fail clearly; searches respect saved game splits and write immutable local outputs.
- **Status:** Implemented — pending human review. Raw CSV search and new extraction are deferred; checkpoint search covers only extracted positions.
- **Dependencies and approvals:** Depends on a completed compatible model run. T-06 remains useful for later performance tuning but is not a correctness dependency.

### M1-T09 — High-Risk Position Search
- **Status:** Absorbed into M1-T08. The first active implementation searches existing compatible checkpoints; raw CSV search remains deferred.

## Public interfaces
- `extract-features [--reuse-checkpoint <path>]`
- `train --checkpoint <path> [--model <name>] [--split-game-ids <path>]`
- `train --checkpoint <path> --automl flaml --time-budget-minutes <n> --outer-split-game-ids <path> --inner-split-game-ids <path>`
- `benchmark-tuning-methods --checkpoint <path> --outer-split-game-ids <path> --inner-split-game-ids <path> --tuning-fold-game-ids <path> --time-budget-minutes 120`
- `explain-models --model-runs <run> [<second-run>] --checkpoint <path> [--sample-size 1000 --sample-seed 46 --time-budget-minutes 20 --worker-threads 12]`
- `predict-fen --model-run <path> --fen <FEN> [--checkpoint <path>] [--scored-row <path>] [--clock-seconds <n> --time-control <base+increment>] [--mover-rating <n> --opponent-rating <n>] [--preceding-fens <FEN> ...] [--format text|json]`
- `search-fens --model-run <path> --checkpoint <path> --split <test|calibration|train> [--top-n 20 --max-games 100]`

The [prediction guide](docs/environment/M1-T08.md) lists the inputs each
saved model requires. The proposed `benchmark-runtime` command belongs to
the deferred M1-T06 milestone.

## Completion target

After M1-T09, the active codebase supports the legacy workflow’s core functions—training, calibrated move-quality scoring, single-FEN prediction, and high-risk position search—through a reproducible CPU-optimized model interface. Different model families may produce different probabilities; functional parity does not promise numerically identical predictions.
