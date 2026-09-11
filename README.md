# Chess Complexity and Move-Error Risk

Active Python codebase for studying how chess-position complexity relates to
centipawn loss (CPL) and move-error risk.

The active implementation lives under `src/chess_complexity/`. The previous
implementation under `legacy model/` is comparison evidence and must not be
modified as part of active development.

## Current implementation status

The active package includes a reproducible CPU model environment, reusable
feature checkpoints, and leakage-safe baseline training.

The feature-checkpoint workflow and comparable CPU baseline training are
implemented. Inference commands remain planned for later milestones.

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
uv run --locked --extra cpu --extra dev chess-complexity --config configs/smoke_m1_t04a.toml benchmark-baselines --checkpoint "results/new results/model_runs/<checkpoint>" --time-budget-minutes 15
```

Without installing the package, use the source tree directly:

```powershell
$env:PYTHONPATH = "src"
python -m chess_complexity workflow-status
```

The remaining reserved workflow commands are:

- `search-fens`
- `predict-fen --fen "..."`

Until their corresponding phases are implemented, these commands exit with a
clear status message instead of pretending that an analysis ran.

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
