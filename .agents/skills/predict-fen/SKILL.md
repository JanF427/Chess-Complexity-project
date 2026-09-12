---
name: predict-fen
description: Score a supplied chess FEN with a completed Chess Complexity model run. Use for position-level move-error probability requests, not checkpoint-wide ranking.
---

# Predict FEN

Use this skill to estimate five move-quality-band probabilities for one supplied
position. The position may be absent from extraction and training.

Require a completed model-run path or an unambiguous model selection already
made in the conversation. If neither exists, inspect completed-run metadata and
ask the user to choose; never silently select the newest model.

Resolve the model's recorded checkpoint. For a relocated checkpoint, pass its
path explicitly. Do not load the full checkpoint table for a one-position score.

Run `predict-fen --model-run <path> --fen <FEN>`. For clock-enabled models,
obtain finite nonnegative clock seconds and a valid `base+increment` time
control. Single-FEN scoring cannot supply engine-derived features, so report
that requirement instead of fabricating values.

Report the five probabilities, threshold flags, model identity, elapsed time,
and that the estimate does not establish generalization beyond the training
population.
