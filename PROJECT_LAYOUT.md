# Chess Complexity Project

This folder is organized into the following working areas:

- `legacy model/`: previous Python source, tests, and archived snapshots; reference only unless a legacy edit is explicitly requested.
- `data/`: raw CSV datasets.
- `results/`: trained models, metrics, FEN-search outputs, and logs.
- `.agents/skills/`: reusable project procedures.

Create new active implementation code outside `legacy model/` in the location named by the approved task.

## Main Scripts

The previous entry points are retained under `legacy model/` for reference:

- `train_move_quality_model.py`: train and evaluate the move-quality models.
- `find_high_risk_fens.py`: rank risky positions using a saved classifier run.
- `predict_error_chances.py`: score one manually supplied FEN.

Do not treat these scripts as the active implementation or modify them unless the user explicitly requests a legacy change.

## Results Layout

- `results/model_runs/`: current model-training runs.
- `results/legacy_model_runs/`: older model runs retained for reference.
- `results/fen_search/`: risky-FEN outputs and follow-up analyses.
- `results/logs/`: captured console output and error logs.
