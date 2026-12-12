# Chess Complexity Project

This folder is organized into the following working areas:

- `src/chess_complexity/`: active Python package.
- `configs/`: versioned experiment and runtime configuration.
- `tests/`: active automated tests.
- `src/chess_complexity/maia/`: frozen upstream adapter, immutable feature
  extensions, fixed-parameter paired experiments, and Maia inference contracts.
- `legacy model/`: previous Python source, tests, and archived snapshots; reference only unless a legacy edit is explicitly requested.
- `data/`: shared datasets. Maia scoring reads `games_with_maia_95.csv`. Pilots
  write `games_with_maia_stockfish_pilot.csv` and full runs write
  `games_with_maia_stockfish.csv`.
- `results/new results/`: active trained models, metrics, FEN-search outputs, and logs.
- `results/legacy results/`: archived outputs retained for reference.
- `.agents/skills/`: reusable project procedures.

Create new active implementation code under `src/chess_complexity/`. Keep command
configuration under `configs/` and active tests under `tests/`.

## Active Commands

The `chess-complexity` command provides configuration validation,
result-directory initialization, workflow status, `extract-features`, `train`,
`benchmark-baselines`, and `benchmark-classification-strategies`. Saved inference
commands are:

- `search-fens`
- `predict-fen`

`extract-maia-features` augments a saved checkpoint into a separate resumable
sidecar; `benchmark-maia` compares its 345 features with the original 318 using
saved LightGBM parameters and inner partitions. `run_jobs --mode maia-pilot`
supervises the combined 200/20/20-game pilot with a maximum 30-minute deadline;
`--mode maia-full` creates a distinct full sidecar and runs the same comparison.
See `docs/maia-experiment.md`. These commands do not run a tuning search.

`train --automl flaml` performs the T-05 bounded LightGBM tuning workflow. It
requires exact outer and inner saved split files and never extracts features.

`explain-models` performs the T-07 bounded TreeSHAP analysis of two completed
LightGBM runs using a shared inner-validation sample. See
`docs/environment/M1-T07.md` for input contracts and report interpretation.

`predict-fen` constructs features for a supplied position using saved checkpoint
metadata; it does not read the checkpoint feature table or source CSV.
`search-fens` verifies the exact checkpoint, selects an explicit saved split, and
scores bounded batches. See `docs/environment/M1-T08.md` for contracts and limits.

Extraction and training are separate stages. A family benchmark validates and
prepares one checkpoint in a deadline-controlled process, then runs families
sequentially against the same saved preparation and split. The classification
strategy benchmark uses only the outer training games to create a saved,
game-disjoint inner train/calibration/validation split; outer calibration and
test games remain unused. Per-run loading and feature-row prediction live in
`modeling/training.py`; FEN inference and checkpoint search live in `inference/`.

## Main Scripts

The previous entry points are retained under `legacy model/` for reference:

- `train_move_quality_model.py`: train and evaluate the move-quality models.
- `find_high_risk_fens.py`: rank risky positions using a saved classifier run.
- `predict_error_chances.py`: score one manually supplied FEN.

Do not treat these scripts as the active implementation or modify them unless the user explicitly requests a legacy change.

## Results Layout

- `results/new results/model_runs/`: current model-training runs.
- `results/new results/explanations/`: local T-07 reports, charts, sampled keys,
  contributions, provenance, and completion/failure evidence.
- `results/new results/fen_search/`: risky-FEN outputs and follow-up analyses.
- `results/new results/logs/`: captured console output and error logs.
- `results/new results/logs/run_jobs/`: supervised run configuration snapshots,
  live status, progress events, and stdout/stderr logs. Launch with
  `python -m chess_complexity.run_jobs start`; see the `start-run` project skill.
