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

Run `predict-fen --model-run <path> --fen <FEN>` with the inputs selected by
the saved model. Check `training_config.json` and the checkpoint's extraction
format. A board-only run needs only the current FEN.

- For scored CSV models using `use_stockfish`, `use_maia` or
  `use_maia_stockfish`, obtain `--scored-row <path>` with a header and one
  successful CSV row whose `pre_fen` matches exactly. Preserve signed mate
  scores and engine settings. Earlier move CSV models requiring engine
  statistics still do not support single-position scoring.
- For clock inputs obtain finite, nonnegative `--clock-seconds` before the
  move and a valid `--time-control` such as `180+2`. Never use the current
  row's post-move `Clock`.
- For ratings supply `--mover-rating` and `--opponent-rating`. A scored row
  containing both Elo fields can supply them instead.
- For board history, pass consecutive quoted `--preceding-fens` oldest first,
  ending just before the current board. Report unavailable offsets. The
  separate live Maia adapter uses its own weights, ratings and seven-position
  history rules. The live adapter accepts shorter histories with
  `--allow-history-padding`. Report padding when used.

Report missing required inputs instead of inventing values.

Report the five probabilities, threshold flags, model identity, elapsed time,
and that the estimate does not establish generalization beyond the training
population.
