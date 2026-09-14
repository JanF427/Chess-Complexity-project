# Balanced 30-second Maia run compared with the previous Maia run

Generated 2026-09-14. This is a descriptive, read-only comparison of saved run
artifacts; it does not establish scientific acceptance.

## Runs

| Role | Run |
|---|---|
| Baseline | `results/new results/model_runs/20260913_050242Z__lightgbm` |
| Candidate | `results/new results/model_runs/20260914_085520Z__lightgbm` |

## Comparability

**Comparable with major caveats.** Both runs use the same five CPL bands, the
same 345 ordered features, the same Maia feature set, and the same fixed
LightGBM parameters. The candidate uses the new population with a known
pre-move clock of at least 30 seconds and a balanced 1,000,000-row training
set. The baseline uses a distinct checkpoint and population. The two held-out
test game lists have zero overlap. The baseline configuration records
`evaluation_partition: inner_validation`; the candidate records `outer_test`.

| Difference | Baseline | Candidate |
|---|---:|---:|
| Training games / rows | 15,955 / 958,526 | 385,552 / 1,000,000 |
| Training class balance | Natural | 200,000 per band |
| Calibration games / rows | 2,000 / 121,428 | 1,998 / 91,212 |
| Test games / rows | 2,000 / 119,268 | 1,995 / 90,238 |
| Severe-blunder test prevalence | 2.57% | 1.59% |
| Feature columns | 345 | 345, exact same order |
| Parameter tuning | Fixed | Same fixed parameters reused |

For the candidate, `raw_prior_adjusted` is the recommended probability output.
It adjusts the equal 20% training priors to the natural calibration priors
before normalizing. Its aggregate held-out log loss is 0.882895, compared with
0.889392 for baseline raw probabilities. The candidate sigmoid calibration was
not selected: its aggregate held-out log loss is 0.904331 and it nearly always
predicts the accurate class.

## Metrics

`Delta = candidate - baseline`. Results are descriptive because the held-out
populations and games differ.

| Task / Target | Metric | Better | Baseline | Candidate | Delta | Leading run | Source |
|---|---|---:|---:|---:|---:|---|---|
| Regression | Log-CPL RMSE | Lower | 0.4507 | 0.7125 | +0.2618 | Baseline | structured |
| Regression | Log-CPL MAE | Lower | 0.3058 | 0.5854 | +0.2796 | Baseline | structured |
| Regression | Log-CPL R2 | Higher | 0.1303 | -1.7313 | -1.8616 | Baseline | structured |
| Regression | Capped-CPL RMSE | Lower | 1.4847 | 1.6817 | +0.1970 | Baseline | structured |
| Accurate | PR-AUC, raw | Higher | 0.8467 | 0.8256 | -0.0211 | Baseline | structured |
| Inaccuracy | PR-AUC, raw | Higher | 0.2951 | 0.2790 | -0.0161 | Baseline | structured |
| Mistake | PR-AUC, raw | Higher | 0.1389 | 0.1171 | -0.0218 | Baseline | structured |
| Blunder | PR-AUC, raw | Higher | 0.1173 | 0.0960 | -0.0212 | Baseline | structured |
| Severe blunder | PR-AUC, raw | Higher | 0.1856 | 0.1238 | -0.0618 | Baseline | structured |
| Accurate | ROC-AUC, raw | Higher | 0.7172 | 0.6870 | -0.0303 | Baseline | structured |
| Inaccuracy | ROC-AUC, raw | Higher | 0.7003 | 0.6453 | -0.0551 | Baseline | structured |
| Mistake | ROC-AUC, raw | Higher | 0.6976 | 0.6482 | -0.0494 | Baseline | structured |
| Blunder | ROC-AUC, raw | Higher | 0.7371 | 0.7167 | -0.0203 | Baseline | structured |
| Severe blunder | ROC-AUC, raw | Higher | 0.8865 | 0.8919 | +0.0054 | Candidate | structured |
| Accurate | Brier, sigmoid-calibrated | Lower | 0.1926 | 0.2013 | +0.0087 | Baseline | structured |
| Inaccuracy | Brier, sigmoid-calibrated | Lower | 0.1359 | 0.1513 | +0.0153 | Baseline | structured |
| Mistake | Brier, sigmoid-calibrated | Lower | 0.0671 | 0.0670 | -0.0001 | Candidate | structured |
| Blunder | Brier, sigmoid-calibrated | Lower | 0.0442 | 0.0404 | -0.0039 | Candidate | structured |
| Severe blunder | Brier, sigmoid-calibrated | Lower | 0.0227 | 0.0145 | -0.0082 | Candidate | structured |
| Multiclass | Log loss, production probabilities | Lower | 0.8894 raw | 0.8829 raw-prior-adjusted | -0.0065 | Candidate | structured |

## Evidence and limitations

Both runs have `completion.json` marked complete, artifact manifests, and
fresh-process reload checks recorded as passed. Neither run contains the newer
`classification_metrics.csv`, calibration-metrics CSV, tuning-results CSV, or
an execution log. The comparison instead uses their saved structured JSON and
per-band CSV files. No model binary, full feature dataset, or source dataset
was read while generating this comparison.
