# Session 3 Representative Task Loop

## Selected task

**P7-T01 - Compare archived feature-ablation runs** was selected by the human.
The task is to compare completed evidence, not to train a new model. The
`compare-model-runs` skill is the procedure used to perform that task.

## Human direction and approved scope

- The human requested use of the existing `compare-model-runs` skill.
- The approved baseline is `20260512_201028__tc_180_0__elo_1800-4000`.
- The approved candidate is `20260512_221055__tc_180_0__elo_1800-4000`.
- The requested output is a local Markdown comparison report.
- The task is read-only: do not load feature datasets or model binaries, alter
  archived runs, train models, or declare scientific acceptance.

## Agent plan

1. Validate the required saved evidence files and their schemas for both runs.
2. Check successful completion markers, traceback/error evidence, population,
   split compatibility, target definitions, feature lists, and tuning settings.
3. Compare the required held-out regression and classification metrics using
   the skill's metric-direction rules.
4. Save the local report, verify it, and preserve all source and legacy
   artifacts unchanged.

## Execution evidence

- Both logs contain the expected pipeline-completion marker.
- Neither log contains a traceback or an unhandled-error marker; occurrences
  of the word “error” are regression-summary text.
- Both split files have SHA-256
  `F38A2FA647C6401A982600F93BBABD5C87E9702F3B086AB62A6CC4BF3CAE8F2D`.
- Both runs contain the required split, feature, metrics, calibration-metrics,
  tuning, and execution-log files. Both are missing `training_config.json`,
  which is recorded as an evidence limitation.
- The local report is
  `results/new results/comparisons/20260825_feature_ablation_244_to_229/comparison.md`.
- No source dataset, feature dataset, model binary, split file, or legacy run
  was modified.

## Review status

The analysis is complete and ready for human review. P7-T01 remains **In
review** until the human accepts the report. This document deliberately omits
metric findings and scientific conclusions; those remain in the local report.
