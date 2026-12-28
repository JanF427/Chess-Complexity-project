# Project Contract: Chess Complexity and Move-Error Risk

## 1. Project Name

**Chess Complexity and Move-Error Risk**

## 2. Purpose and Intended Users

This is a research-oriented Python project that studies how the complexity of a chess position relates to move quality. It converts Lichess games and Stockfish evaluations into move-level data, derives features from the position before each move, and trains models to estimate centipawn loss (CPL) and the probability of five exclusive move-quality bands: accurate, inaccuracy, mistake, blunder, and severe blunder.

The primary users are the project researcher and technical collaborators who need reproducible experiments, interpretable metrics, ranked high-risk positions, and probability estimates for individual FEN positions. The specific institution, publication venue, and external audience are **Unknown**.

## 3. Current State and Desired Outcome

The default workflow uses the local `data/games_with_maia_stockfish.csv` export.
It preserves the Maia predictions and game assignments from
`data/games_with_maia_95.csv` and adds independent Stockfish evaluations.
These datasets and generated artifacts stay outside Git. Earlier experiments
used move CSVs such as `data_higher_ELO.csv`.

The previous Python implementation is retained under `legacy model/` as read-only comparison evidence. New active code should be created outside that folder when requested and published to the private GitHub repository identified in `AGENTS.md`.

The [active workflow](docs/maia-stockfish-checkpoint.md) extracts 363 available
inputs into one checkpoint. The default LightGBM models use 318 current-board
features. Researchers can compare other groups and earlier boards on the
same positions by changing training settings and reusing that checkpoint.

## 4. Expected Inputs

- The scored CSV includes `pre_fen`, the retained Maia moves and probabilities,
  Stockfish scores, player and clock information, original CPL and source splits.
  The earlier move CSV workflow reconstructs pre-move boards from consecutive
  post-move FENs and can read `Eval_Var*` and `Eval_Depth*` columns.
- A research request or hypothesis, such as a feature ablation, population filter, model comparison, high-risk-position search, or single-FEN probability estimate.
- Experiment settings, feature switches, CPL thresholds, random seeds, game counts, and resource limits.
- When scoring an existing model: its saved model files, ordered feature list, split identifiers, and `training_config.json`.
- For single-position scoring, supply the pre-move FEN and the
  [inputs required by the saved model](docs/environment/M1-T08.md), including
  a matching scored row when the model uses exported candidate features.

## 5. Expected Outputs

- Timestamped training artifacts under `results/new results/model_runs/`, including the configuration, game splits, feature columns, trained models, regression and classification metrics, calibration results, feature importance, logs, and evaluation plot.
- Ranked position analyses under `results/new results/fen_search/` and per-band probabilities for requested FEN positions.
- Concise findings that state the tested population, configuration, held-out metrics, limitations, and file locations.
- Scoped source, test, or documentation changes in the active implementation area named by the approved request. Do not place new implementation work under `legacy model/`.

## 6. Scope

- Validate and process the existing Lichess/Stockfish move data without loading the full multi-gigabyte datasets unnecessarily. Optimize the code for run time.
- Extract the enabled pre-move features once per compatible dataset and
  extraction configuration. Validate and save the checkpoint, then reuse it
  for later fits. Build optional board history at training time.
- Build capped log-CPL regression targets and the five existing exclusive CPL classification targets.
- Keep games disjoint across training, calibration and test. For the full
  scored export, reserve 2,000 of the 25,000 source training games for
  calibration and retain the original 5,000 test games. Train, calibrate and
  evaluate the configured models, including LightGBM and XGBoost.
- Reuse saved configurations and ordered feature columns for compatible inference.
- Search datasets for high-risk FENs, score individual FENs, compare runs, inspect errors, and report reproducible evidence.
- Maintain relevant tests, path portability, run metadata, and project documentation.
- Use `legacy model/` only to understand or compare earlier behavior unless a human explicitly requests a legacy edit.

### End-to-End ML Workflow

Agent workflow: validate the data and approved population -> preprocess and engineer features, saving or loading a compatible feature checkpoint -> construct targets -> create leakage-safe game-disjoint train, calibration, and test splits -> tune and train approved models -> calibrate probabilities and evaluate on held-out data -> save reproducible artifacts -> run compatible inference -> report evidence for human review.

## 7. Non-Goals

- Building a production API, website, live chess assistant, or autonomous move-playing system.
- Replacing Stockfish or recommending the objectively best move during live play.
- Treating correlations or model probabilities as causal explanations of human behavior.
- Claiming that results generalize beyond the sampled ratings, time controls, dates, and filters without separate evidence.
- Downloading new Lichess archives, running new Stockfish ingestion jobs, or redesigning the modeling approach unless a human explicitly requests it.

## 8. Constraints and Boundaries

### Required

- Use the existing Python data and modeling stack, including pandas, python-chess, scikit-learn, LightGBM, XGBoost, Optuna, NumPy, joblib, and Matplotlib where applicable.
- Keep games wholly within one split and evaluate final results only on the held-out test games.
- Preserve the existing CPL-band definitions and training configuration unless a human approves a scientific change.
- Match inference features to the saved training configuration and exact feature-column order.
- Keep active source portable relative to the project root, preserve the `data/` and active `results/new results/` layout, and create new timestamped outputs rather than overwriting prior evidence.
- Before any full-dataset feature extraction, training, or tuning run, validate the complete pipeline with a bounded sample or reduced configuration. The small run must finish without unhandled errors, preserve game-disjoint splits, and produce the expected schema and artifacts before a full run may begin. A compatible saved feature checkpoint may be used to test the checkpoint-loading path instead of repeating extraction. Multi-hour runs still require explicit human approval.

### Prohibited

- Do not use raw CPL, the played move's outcome, or post-outcome engine information as predictors when that would leak the target.
- Do not fabricate, omit, or selectively relabel failed runs or unfavorable metrics.
- Do not modify raw datasets, trained artifacts, split files, or prior results in place.
- Do not publish data, models, or conclusions externally or use the system for live-game assistance without human approval.

### Additional Constraints

- Feature extraction, Stockfish analysis, hyperparameter tuning, and multi-gigabyte CSV scans can require substantial CPU, memory, storage, and time. Generating new scores requires a local Stockfish engine. Downloading source games requires network access. Extraction from a completed scored CSV needs neither.
- Automated tests cover active extraction, configuration, split contracts, all eight baseline families, fresh-process model reload, and supervised worker failures. Passing tests do not establish scientific acceptance or exhaustive chess-feature correctness.
- Dataset licensing, privacy review, compute budget, and formal model-acceptance criteria are **Unknown**.

### Compute Environment and CPU/GPU Policy

- The reference execution environment observed on 2026-08-19 is a Windows workstation with an AMD Ryzen 7 9700X CPU (8 cores and 16 logical processors), approximately 61.6 GB of RAM, and an AMD Radeon RX 7800 XT GPU. Available storage is variable and must be checked immediately before a resource-intensive run.
- CPU execution is the default and reference mode because data loading, feature extraction, and much of preprocessing remain CPU-bound. The agent may use CPU execution independently for non-destructive checks, targeted tests, and bounded small validation runs within the approved method.
- GPU acceleration is permitted only when the installed software and device have been verified as compatible, the run incurs no unapproved cost or dependency change, and the execution mode is recorded in the run configuration. The detected AMD GPU must not be assumed to support the project's XGBoost GPU path without a successful compatibility check.
- The agent may reuse an already approved GPU configuration for bounded validation runs. It must obtain human approval before the first GPU use for a configuration, any GPU-related dependency or environment change, remote or paid compute, or a full or multi-hour GPU run.
- Before a resource-intensive run, record the available CPU, memory, storage, accelerator status, and relevant thread/device settings in the run metadata so results are reproducible on a different machine.

## 9. Agent Responsibility and Authority

The agent is responsible for validating inputs, preserving split and feature consistency, executing approved analyses, recording configurations, checking outputs, and explaining results and limitations without overstating them.

The agent may independently inspect repository files, select the latest complete compatible model run, perform non-destructive data checks, run targeted tests, diagnose failures, and create new timestamped reports or artifacts within the established method.

The agent must stop and ask a human before downloading large datasets; starting a multi-hour or multi-day Stockfish/training job; deleting, overwriting, or moving source data or prior results; changing CPL bands, populations, feature definitions, split policy, or evaluation criteria; incurring cost; publishing data, models, conclusions, or public releases; merging a pull request; or declaring a model scientifically acceptable when no acceptance threshold has been defined. Task-scoped source changes may be pushed to the authorized private GitHub repository as draft pull requests under the standing instruction in `AGENTS.md`.

Before deleting any directory that contains files or subdirectories, the agent must report the exact target path and a contents summary (including file count and total size where practical) and obtain explicit user confirmation. An explicitly requested empty-directory deletion may proceed without an additional confirmation.

## 10. Definition of Done and Required Evidence

| Completion condition | Required evidence |
|---|---|
| The requested population and inputs are valid and traceable. | Dataset path and schema check, filters, game/ply counts, and source/configuration recorded in the run output. |
| Training and evaluation are leakage-resistant and reproducible. | Saved random seeds and `training_config.json`; `split_game_ids.csv` showing disjoint game-level train, calibration, and test sets; exact `feature_columns.csv`. |
| All requested models complete and are evaluated on held-out data. | Saved model files plus regression metrics and raw/calibrated metrics for all five CPL bands; completion log contains no unhandled error. |
| Downstream outputs use a compatible trained model. | Search or FEN-scoring output identifies the model directory and uses its saved configuration and feature order; any missing-feature warning is reported. |
| The result is reviewable and does not overclaim. | Concise report with file locations, metrics, assumptions, limitations, and test results, followed by human approval when scientific acceptance or external use is requested. |
