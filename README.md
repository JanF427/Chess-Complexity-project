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
