# Chess Complexity and Move-Error Risk

Active Python codebase for studying how chess-position complexity relates to
centipawn loss (CPL) and move-error risk.

The active implementation lives under `src/chess_complexity/`. The previous
implementation under `legacy model/` is comparison evidence and must not be
modified as part of active development.

## Current implementation status

Phase 2 of the project roadmap is complete: the package structure,
configuration system, portable paths, command-line interface, logging setup,
dependency metadata, and lightweight test harness are present.

The data, feature, modeling, and inference commands are intentionally marked as
planned. Later phases will implement them without changing their public command
names.

## Setup

Python 3.11 or newer is required.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

The dependency installation includes the project's existing scientific stack,
including pandas, python-chess, scikit-learn, XGBoost, and Optuna.

## Commands

After installation:

```powershell
chess-complexity workflow-status
chess-complexity --config configs/default.toml validate-config --require-data
chess-complexity --config configs/default.toml init-results
```

Without installing the package, use the source tree directly:

```powershell
$env:PYTHONPATH = "src"
python -m chess_complexity workflow-status
```

The reserved workflow commands are:

- `extract-features`
- `train`
- `search-fens`
- `predict-fen --fen "..."`

Until their corresponding phases are implemented, these commands exit with a
clear status message instead of pretending that an analysis ran.

## Tests

The Phase 2 checks use only the Python standard library:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

Large source datasets and generated artifacts remain local and ignored by Git.
New model outputs will use timestamped directories under
`results/new results/model_runs/`; FEN-search outputs and logs are saved under
the same active-results root.
