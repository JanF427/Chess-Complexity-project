# Chess Complexity and Move-Error Risk

Active Python codebase for studying how chess-position complexity relates to
centipawn loss (CPL) and move-error risk.

Original project code is licensed under **AGPL-3.0-only**; see [LICENSE](LICENSE)
and [third-party notices](THIRD_PARTY_NOTICES.md). Third-party terms are preserved.

The optional frozen **Maia-3 5M + Elo/time** experiment adds 27 cached features to
the existing 318-feature checkpoint. It provides `extract-maia-features`,
`benchmark-maia`, and saved-model inference with explicit history padding.
See [the experiment guide](docs/maia-experiment.md) for installation, provenance,
the bounded pilot, resumption, and fixed-parameter comparisons.

The active implementation lives under `src/chess_complexity/`. The previous
implementation under `legacy model/` is comparison evidence and must not be
modified as part of active development.

## Current implementation status

The active package includes a reproducible CPU model environment, reusable
feature checkpoints, and leakage-safe baseline training.

The feature-checkpoint workflow, comparable CPU baseline training, and saved-model
inference are implemented. Searches score only positions already present in a
compatible feature checkpoint; raw CSV search remains deferred.

## Setup

Python 3.11 or newer is supported. The reference development environment is
64-bit Python 3.12 managed by [uv](https://docs.astral.sh/uv/).

```powershell
uv python install 3.12
uv sync --extra cpu --extra dev --locked
```

The ignored `.venv` is created automatically. The `cpu` extra adds FLAML,
SHAP, LightGBM, and CatBoost to the existing scientific stack, including
pandas, python-chess, scikit-learn, XGBoost, and Optuna. The default project
configuration remains CPU-only; this setup does not enable GPU execution.

## Commands

After synchronization:

```powershell
uv run --locked --extra cpu --extra dev chess-complexity workflow-status
uv run --locked --extra cpu --extra dev chess-complexity --config configs/default.toml validate-config --require-data
uv run --locked --extra cpu --extra dev chess-complexity --config configs/default.toml init-results
uv run --locked --extra cpu --extra dev chess-complexity extract-features --sample-games 2 --sampling-mode first
uv run --locked --extra cpu --extra dev chess-complexity train --checkpoint "results/new results/model_runs/<checkpoint>"
uv run --locked --extra cpu chess-complexity predict-fen --model-run "results/new results/model_runs/<model-run>" --fen "<FEN>"
uv run --locked --extra cpu chess-complexity search-fens --model-run "results/new results/model_runs/<model-run>" --checkpoint "results/new results/model_runs/<checkpoint>" --split test --top-n 20 --max-games 100
uv run --locked --extra cpu --extra dev chess-complexity --config configs/smoke_m1_t04a.toml benchmark-baselines --checkpoint "results/new results/model_runs/<checkpoint>" --time-budget-minutes 15
uv run --locked --extra cpu --extra dev chess-complexity --config configs/m1_t04a_23955_games.toml benchmark-classification-strategies --checkpoint "results/new results/model_runs/<checkpoint>" --outer-split-game-ids "results/new results/comparisons/<t04a>/split_game_ids.csv" --time-budget-minutes 15
```

Without installing the package, use the source tree directly:

```powershell
$env:PYTHONPATH = "src"
python -m chess_complexity workflow-status
```

`predict-fen` scores any valid non-terminal standard-chess position using the
exact FEN features recorded by a completed model run. A clock-enabled model also
requires `--clock-seconds` and `--time-control`; engine-feature models are not
supported for one-position scoring. The command never invents missing inputs.

`search-fens` scores an explicit, compatible checkpoint and limits the work to
the selected saved split. It writes timestamped local CSV and provenance files
under `results/new results/fen_search/`. Its overall ranking is the maximum of
the four error-band probabilities, so it does not weight error severity.

`extract-features` writes a timestamped immutable checkpoint under
`results/new results/model_runs/`. Reuse one only with an exact source and
extraction-configuration match:

```powershell
chess-complexity extract-features --sample-games 2 --sampling-mode first --reuse-checkpoint "results/new results/model_runs/<checkpoint>"
```

`benchmark-baselines` compares fixed dummy, linear, tree, LightGBM, CatBoost,
and XGBoost CPU baselines using one immutable checkpoint and game split. Its
reported latency is warmed prediction on precomputed feature rows; end-to-end
FEN scoring remains part of the later inference milestone.

LightGBM is the provisional default baseline with a multiclass classifier.
`train --classification-strategy one-vs-rest` is currently supported for
LightGBM and saves five binary model scores plus a row-normalized five-column
probability interface. `benchmark-classification-strategies` compares it with
the multiclass strategy on a game-disjoint inner split derived only from the
saved outer training games. Raw and sigmoid-calibrated results are both saved;
outer calibration and test games remain reserved for later final evaluation.

Checkpoint version 2 fixes hanging-material perspective, retains clock history
before dropping rows, and uses the previous recorded Lichess clock without adding
the increment twice. During check, hypothetical opponent move-based features are
missing (`NaN`); static features remain available. A turn-flipped checked board
is not a valid chess position. Passed-pawn file scanning was verified and is
unchanged. Version 1 checkpoints are preserved but require new extraction for
these corrected semantics; saved M1-T03 models remain loadable.

The suite budget includes isolated checkpoint preparation, all family workers,
and fresh-process reload verification. Each worker reads the same prepared data
and game split, without rehashing the source CSV. The comparison includes whole
worker elapsed time, stage timings, process peak working set, both prediction
latencies, raw/calibrated metrics and curves, warnings, and identity hashes.
Process termination and final report writing may add a small shutdown overhead
after the deadline. Per-run elapsed time ends after reload verification; the
suite's worker elapsed time also includes final metadata sealing and publication.
Prepared data is retained locally in the comparison directory for auditability.

Calibration fits only on calibration games, with no implicit five-fold minimum.
Undefined band ranking metrics carry an explanation. Each saved run includes
ten held-out feature rows (or fewer on tiny tests) and expected predictions for
fresh-interpreter verification. These are generated local artifacts, never source.

## Supervised long runs

For an approved long run, use the controller rather than launching independent
extractors and checkpoint watchers. It snapshots configuration, records the actual
controller PID and resources, prevents duplicate supervised runs with an OS lock,
and passes its completed checkpoint directly to the benchmark. On Windows its
worker tree is terminated if the controller exits.

```powershell
.venv/Scripts/python.exe -m chess_complexity.run_jobs start --config configs/default.toml --extraction-workers 12 --benchmark-minutes 360
```

The returned directory under `results/new results/logs/run_jobs/` contains
`status.json`, `events.jsonl`, `stdout.log`, `stderr.log`, and an immutable config
snapshot. Read `status.json` again after the launching command exits to confirm
that its heartbeat and phase counts advance. The printed launcher PID may be
an idle Windows virtual-environment redirector; use the controller PID in status
and inspect its process tree before diagnosing or stopping a run.

Progress reports source scanning, selected rows, pre-move validation, completed
feature rows, hashing, checkpoint writing, and the current benchmark family.
The feature ETA covers only that phase. A heartbeat alone does not prove that
feature rows are advancing. Extraction uses bounded batches while preserving
feature values and original row order; worker count is excluded from checkpoint
compatibility.

Use `--mode extract` for extraction only or `--checkpoint <exact-compatible-path>`
to skip extraction and benchmark an existing checkpoint. After launcher changes,
`--mode probe --benchmark-minutes 1` checks child processes and heartbeat without
processing data. The project procedure is `.agents/skills/start-run/SKILL.md`.

The controller does not enable automatic retries or notifications. A failed run
keeps its logs and prevents downstream training; inspect its error before a new
attempt. Long-run authorization is still required by the project contract.

For `--mode classification-strategy-benchmark`, both `--checkpoint` and
`--outer-split-game-ids` are required and must exist before launch. This mode
reports regression fit, classifier fit, calibration, evaluation, serialization,
and verification stages, including each binary class for one-vs-rest.
Strategy run metadata identifies scoring as `inner_validation`; its saved
`split` describes the actual inner assignment (the historical `test` label in
split CSVs denotes inner validation for these runs). New reload checks cover
raw and calibrated probabilities, including independent one-vs-rest scores.
Older artifacts remain readable and are not rewritten by these checks.

## T-05 LightGBM tuning

T-05 searches LightGBM regression and multiclass classification parameters with
three game-disjoint folds inside the saved inner training partition. It does not
use the inner calibration/validation or outer calibration/test games for search.

```powershell
.venv/Scripts/python.exe -m chess_complexity --config configs/m1_t05_lightgbm_tuning.toml train --checkpoint "results/new results/model_runs/20260912_113554Z__feature_checkpoint" --automl flaml --time-budget-minutes 60 --outer-split-game-ids "results/new results/comparisons/20260912_113907Z_3ffec3aa__cpu_baselines/split_game_ids.csv" --inner-split-game-ids "results/new results/comparisons/20260912_131045Z_9c05c9d6__lightgbm_classification_strategies/inner_split_game_ids.csv"
```

The original representative CFO run is retained as historical evidence. It
stopped regression early after interpreting a temporary empty FLAML suggestion
as completion. The follow-up comparison corrects that handling, supplies the
fixed baseline to each searcher, enables time-cost-aware CFO behavior, and
reuses duplicate parameter proposals rather than refitting them.

```powershell
.venv/Scripts/python.exe -m chess_complexity --config configs/m1_t05_cfo_vs_random.toml benchmark-tuning-methods --checkpoint "results/new results/model_runs/20260912_113554Z__feature_checkpoint" --outer-split-game-ids "results/new results/comparisons/20260912_113907Z_3ffec3aa__cpu_baselines/split_game_ids.csv" --inner-split-game-ids "results/new results/comparisons/20260912_131045Z_9c05c9d6__lightgbm_classification_strategies/inner_split_game_ids.csv" --tuning-fold-game-ids "results/new results/comparisons/20260912_150640Z_f2ca1938__lightgbm_tuning/tuning_fold_game_ids.csv" --time-budget-minutes 120
```

The supervised equivalent uses `--mode tuning-method-benchmark` with the same
checkpoint and three split arguments. It runs CFO and random search sequentially:
20 minutes each for regression and 40 minutes each for classification, then
fits fixed, CFO-selected, and random-selected final models on the same inner
partitions. Outputs are inner-validation evidence only.

## T-07 SHAP explanations

`explain-models` checks that two completed LightGBM runs have the same
checkpoint, targets, feature order, and saved inner split. It samples 1,000
inner-validation move rows with seed 46, retains missing feature values, and
uses raw, tree-path-dependent TreeSHAP values for log-CPL and each raw class
score. It writes a timestamped local HTML report, CSV tables, sampled keys,
predictions, and compressed SHAP arrays under `results/new results/explanations/`.

```powershell
.venv/Scripts/python.exe -m chess_complexity --config configs/m1_t07_shap_explanations.toml explain-models --model-runs "results/new results/model_runs/20260912_182556Z__lightgbm" "results/new results/model_runs/20260912_182719Z__lightgbm" --checkpoint "results/new results/model_runs/20260912_113554Z__feature_checkpoint"
```

The report compares rankings without choosing a winning model. Its prediction
tables distinguish the additive raw outputs from displayed raw and calibrated
probabilities; correlated features may share attribution, and the explanations
describe model behavior rather than causes of move errors.

## Tests

Run the project checks in the locked CPU environment:

```powershell
uv lock --check
uv pip check
uv run --locked --extra cpu --extra dev pytest
uv run --locked --extra cpu --extra dev ruff check tests/test_cpu_environment.py
```

Large source datasets and generated artifacts remain local and ignored by Git.
New model outputs will use timestamped directories under
`results/new results/model_runs/`; FEN-search outputs and logs are saved under
the same active-results root.
