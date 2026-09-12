---
name: compare-model-runs
description: Compare two completed Chess Complexity and Move-Error Risk model-run directories and summarize their configuration, feature, split, regression, classification, and calibration differences. Use when the user asks to compare, rank, validate, or summarize two runs under results/model_runs or results/legacy_model_runs, including feature-ablation and configuration experiments. Produce a comparability assessment and a table of the most important held-out metrics. Do not use this skill to train models, modify prior runs, or declare scientific acceptance.
---

# Compare Model Runs

Compare both runs read-only. Never overwrite or modify their contents.

Do not load `chess_features_dataset.csv`, model JSON files, or joblib files. Use the saved metric, configuration, feature, split, and log files instead.

## Goal

Determine how two model runs differ and summarize their most important held-out performance metrics without overstating small differences.

## Inputs

Require:

- Baseline model-run directory
- Candidate model-run directory

Accept optionally:

- A stated experimental hypothesis
- A requested metric subset
- Markdown, CSV, or XLSX output preference

If the user does not label the runs, treat the first as the baseline and the second as the candidate and state that assumption.

## Procedure

### 1. Validate Both Runs

Inspect the existence and schema of:

- `training_config.json`
- `split_game_ids.csv`
- `feature_columns.csv`
- `classification_metrics.csv`
- `classification_calibration_metrics.csv`
- `classification_tuning_results.csv`
- `execution_output.txt`

Check each execution log for a successful pipeline-completion marker and an unhandled traceback or error. Report missing files instead of inventing their contents.

Treat a saved absolute data or checkpoint path as recorded provenance. Check its current existence separately; do not reject an otherwise complete run solely because an old absolute path no longer resolves.

### 2. Determine Comparability

Compare:

- Dataset identity and population filters
- Number of games and sampling settings
- Time-control and Elo filters
- CPL-band definitions and decision thresholds
- Game-split seeds and split sizes
- Exact `split_game_ids.csv` contents or hashes
- Classification tuning objective and trial count
- Feature counts and added or removed features
- Enabled feature groups

Classify the comparison as:

- `Directly comparable` - same target definitions, population, and test games
- `Comparable with caveats` - compatible targets but a different test population or another material setting
- `Not directly comparable` - incompatible target definitions or units, or missing critical evidence

Treat a feature-set difference as a comparison dimension, not an incompatibility, when it is the intended experimental variable.

If a legacy run lacks `training_config.json`, continue only with available evidence and label the configuration comparison as unverified.

### 3. Select Metrics

For regression, prefer:

- Test log-CPL RMSE
- Test log-CPL MAE
- Test R2
- Test CPL RMSE
- Test CPL MAE

Use a structured regression-metrics file when one exists. Otherwise, extract only clearly labeled test values from `execution_output.txt` and label their source as `log-derived`.

For each classification band, use:

- PR-AUC as the primary discrimination metric
- ROC-AUC as the secondary discrimination metric
- Calibrated test Brier score as the primary probability-quality metric
- Calibrated test log loss as the secondary probability-quality metric

Read PR-AUC and ROC-AUC from the `raw` rows of `classification_metrics.csv`. Read Brier score and log loss from its `calibrated` rows.

Use `classification_calibration_metrics.csv` only as a calibration-split diagnostic, not as the primary held-out result.

Compare precision, recall, F1, accuracy, and confusion counts only when both runs use the same test games and decision thresholds. Do not headline accuracy for rare error bands.

### 4. Calculate Differences

Calculate:

`delta = candidate - baseline`

Treat higher values as better for:

- PR-AUC
- ROC-AUC
- R2
- Precision
- Recall
- F1

Treat lower values as better for:

- RMSE
- MAE
- Brier score
- Log loss

Preserve full precision during calculations and round only displayed values. Do not create a composite score or declare an overall winner unless the user supplies an explicit weighting or acceptance rule.

### 5. Produce the Result

Return:

1. Run identities and the baseline/candidate assignment
2. Comparability status with a short justification
3. Material configuration, split, and feature differences
4. Primary metrics table
5. Short interpretation
6. Limitations and missing evidence

Use this table for the primary comparison:

| Task / Target | Metric | Better | Baseline | Candidate | Delta | Leading Run | Source |
|---|---|---|---:|---:|---:|---|---|

Put the most important metrics first. Keep one row per metric and target. Identify values as structured or log-derived in the `Source` column.

Avoid treating a numerically leading run as scientifically acceptable. If no materiality or acceptance threshold exists, describe the differences as descriptive only.

## Checks

Before returning:

- Confirm that both run paths and labels are reported.
- Confirm that every available CPL band appears exactly once per selected metric.
- Confirm that raw and calibrated rows were not mixed incorrectly.
- Confirm metric direction before naming a leading run.
- Confirm split compatibility and test positive rates were checked.
- Confirm missing configuration or legacy evidence is labeled.
- Confirm no large feature dataset or model binary was loaded.
- Confirm no source data, model, split file, or prior result was modified.
- State remaining uncertainty and unresolved acceptance criteria.
