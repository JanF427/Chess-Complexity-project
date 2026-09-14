---
name: shap-analysis
description: Run bounded SHAP explanations for completed Chess Complexity LightGBM runs, including models with cached Maia features. Use for global feature importance or local contribution reports from saved models.
---

# SHAP Analysis

Read `PROJECT.md`, `PROJECT_LAYOUT.md`, and `docs/environment/M1-T07.md`.
Use the existing `explain-models` CLI and saved artifacts. For Maia models also
read the saved-inference and provenance guidance in `docs/maia-experiment.md`.

## Select and validate inputs

- Honor a supplied run. When the user requests the latest run, inspect
  `results/new results/model_runs/*/training_config.json` and `completion.json`;
  select the newest completed matching run by saved creation time. For "latest
  Maia", require `identities.feature_extension`; report the exact path and
  whether `identities.maia_experiment.pilot` is true. With no selection context,
  ask which run to explain.
- Resolve `checkpoint.path` and `identities.feature_extension.path` from the
  run. A relocated artifact must keep its recorded hashes. Select a configuration
  matching the checkpoint extraction, target definitions, and original outer
  split, using the saved launch/configuration evidence. The run's `split` is an
  inner split and must not be substituted for the outer configuration.
- One model is sufficient. Two-model reports require identical feature order,
  checkpoint, target, and split identities. A 318-feature baseline and a
  345-feature Maia candidate need separate reports; do not duplicate a model or
  weaken the identity checks to force a comparison.
- The command currently requires the inner split to cover all configured outer
  training games. A reduced Maia pilot does not satisfy this contract; report
  that limitation rather than changing splits or silently choosing another run.

## Execute

Check available memory, disk, and competing jobs. Default to 1,000 uniformly
sampled inner-validation move rows, seed 46, 12 CPU threads, and a 20-minute
deadline unless the user requests other limits. Reduce sample size only when
needed and disclose it. A request to perform SHAP authorizes this bounded
analysis; it does not require training or feature extraction.

```powershell
.venv/Scripts/python.exe -m chess_complexity --config <matching-config.toml> explain-models --model-runs <completed-run> --checkpoint <recorded-checkpoint> --sample-size 1000 --sample-seed 46 --worker-threads 12 --time-budget-minutes 20
```

For two compatible runs, list both after `--model-runs`. Supply
`--feature-extension <path>` only to relocate the same sealed Maia cache.
The command validates and joins cached Maia rows by game/ply after sampling;
no Maia weight loading or fresh neural-network inference is needed.

Keep execution attached or supervised until completion, with concise progress
updates. Outputs receive a unique directory under
`results/new results/explanations/`; retain failed/timed-out evidence. Do not
retry an unchanged failure indefinitely or overwrite prior reports.

## Verify and deliver

Require `completion.json` to say `complete`, verify the saved artifact hashes,
and inspect `verification.json` for passed reconstruction of regression, raw
class scores, and softmax probabilities. Confirm sample size, split, ordered
features, model identity and, for Maia, the sealed cache and recorded upstream
code/weight revisions and checksums in `provenance.json`. Inspect representative
global and local charts, then link `report.html` and summarize the leading
features for regression and the error bands. Keep generated reports local.

Explain contributions in their actual units: log1p capped CPL in pawns for
regression, raw class scores for classification. Calibrated probabilities are
context, not additive SHAP outputs. Correlated features can share attribution;
these explain model behavior rather than causes of human mistakes. Maia inputs
are explained as LightGBM predictors, not as attributions inside the Maia neural
network. Preserve the experiment's preliminary status when training-data overlap
has not been excluded.
