# Chess Complexity Project

This folder is organized into the following working areas:

- `src/chess_complexity/`: active Python package.
- `configs/`: versioned experiment and runtime configuration.
- `tests/`: active automated tests.
- `src/chess_complexity/maia/`: summaries of precomputed candidates and the
  separate frozen Maia adapter, feature extensions and experiments.
- `legacy model/`: previous Python source, tests, and archived snapshots; reference only unless a legacy edit is explicitly requested.
- `data/`: local datasets. Stockfish scoring reads `games_with_maia_95.csv`.
  Pilots write `games_with_maia_stockfish_pilot.csv`. The default extraction
  input is the full export, `games_with_maia_stockfish.csv`.
- `results/new results/`: active trained models, metrics, FEN-search outputs, and logs.
- `results/legacy results/`: archived outputs retained for reference.
- `.agents/skills/`: reusable project procedures.

Create new active implementation code under `src/chess_complexity/`. Keep command
configuration under `configs/` and active tests under `tests/`.

## From scored CSV to model

The [scored CSV guide](docs/maia-stockfish-checkpoint.md) covers extraction,
splits and prediction. The [training guide](docs/training-features.md)
shows how to choose different inputs for each fit.

| File | Role |
|---|---|
| [configs/default.toml](configs/default.toml) | Full 30,000-game preset. Extract 363 inputs and start training on 318 board features. |
| [configs/maia_stockfish_smoke.toml](configs/maia_stockfish_smoke.toml) | Check all 363 inputs on 31 games. |
| [configs/default_original.toml](configs/default_original.toml) | Earlier move CSV settings for `data_higher_ELO.csv`. |

The following paths are relative to `src/chess_complexity/`.

| Module | Responsibility |
|---|---|
| `data/process_maia_stockfish.py` | Generate Stockfish scores if a scored export is needed. Skip this step when the export exists. |
| `data/scored.py` and `data/pipeline.py` | Read whole games, retain source assignments and validate pre-move positions. |
| `maia/scored.py` and `features/` | Calculate retained candidate summaries, Stockfish statistics, loss-band probabilities, clock and board features. |
| `checkpoints.py` | Create or validate an immutable checkpoint with ordered feature groups. |
| `modeling/training.py` and `modeling/history.py` | Select inputs, assign games, exclude failed scores from model rows and attach earlier boards. |
| `inference/scoring.py` | Reproduce saved inputs for a supplied FEN or search a saved checkpoint split. |

## Active Commands

The `chess-complexity` command provides configuration validation,
result-directory initialization, workflow status, `extract-features`, `train`,
`benchmark-baselines`, and `benchmark-classification-strategies`. Saved inference
commands are:

- `search-fens`
- `predict-fen`

For the default CSV, use `extract-features` followed by `train --checkpoint <directory>`.
The separate Maia experiment uses `extract-maia-features` to augment an earlier
board checkpoint. `benchmark-maia` compares its 345 features with the original 318 using
saved LightGBM parameters and inner partitions. `run_jobs --mode maia-pilot`
supervises the combined 200/20/20-game pilot with a maximum 30-minute deadline;
`--mode maia-full` creates a distinct full sidecar and runs the same comparison.
See `docs/maia-experiment.md`. These commands do not run a tuning search.

`train --automl flaml` performs the T-05 bounded LightGBM tuning workflow. It
requires exact outer and inner saved split files and never extracts features.

`explain-models` performs the T-07 bounded TreeSHAP analysis of one or two
compatible LightGBM runs using an inner-validation sample. See
`docs/environment/M1-T07.md` for input contracts and report interpretation.

`predict-fen` uses saved checkpoint metadata without loading the full feature
table or source CSV. Models trained on exported Maia or Stockfish candidates
require a separate one-row CSV via `--scored-row`.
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

- `results/new results/model_runs/`: separate timestamped directories for feature checkpoints and model runs.
- `results/new results/explanations/`: local T-07 reports, charts, sampled keys,
  contributions, provenance, and completion/failure evidence.
- `results/new results/fen_search/`: risky-FEN outputs and follow-up analyses.
- `results/new results/logs/`: captured console output and error logs.
- `results/new results/logs/run_jobs/`: supervised run configuration snapshots,
  live status, progress events, and stdout/stderr logs. Launch with
  `python -m chess_complexity.run_jobs start`; see the `start-run` project skill.
