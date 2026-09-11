# Chess Complexity Project

This folder is organized into the following working areas:

- `src/chess_complexity/`: active Python package.
- `configs/`: versioned experiment and runtime configuration.
- `tests/`: active automated tests.
- `legacy model/`: previous Python source, tests, and archived snapshots; reference only unless a legacy edit is explicitly requested.
- `data/`: raw CSV datasets.
- `results/new results/`: active trained models, metrics, FEN-search outputs, and logs.
- `results/legacy results/`: archived outputs retained for reference.
- `.agents/skills/`: reusable project procedures.

Create new active implementation code under `src/chess_complexity/`. Keep command
configuration under `configs/` and active tests under `tests/`.

## Active Commands

The `chess-complexity` command currently provides configuration validation,
result-directory initialization, and a roadmap status view. Stable command names
are reserved for later implementation phases:

- `extract-features`
- `train`
- `search-fens`
- `predict-fen`

Until implemented, reserved commands exit with a clear message and do not create
analysis artifacts.

## Main Scripts

The previous entry points are retained under `legacy model/` for reference:

- `train_move_quality_model.py`: train and evaluate the move-quality models.
- `find_high_risk_fens.py`: rank risky positions using a saved classifier run.
- `predict_error_chances.py`: score one manually supplied FEN.

Do not treat these scripts as the active implementation or modify them unless the user explicitly requests a legacy change.

## Results Layout

- `results/new results/model_runs/`: current model-training runs.
- `results/new results/fen_search/`: risky-FEN outputs and follow-up analyses.
- `results/new results/logs/`: captured console output and error logs.
- `results/new results/logs/run_jobs/`: supervised run configuration snapshots,
  live status, progress events, and stdout/stderr logs. Launch with
  `python -m chess_complexity.run_jobs start`; see the `start-run` project skill.
