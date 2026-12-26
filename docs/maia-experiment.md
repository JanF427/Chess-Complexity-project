# Frozen Maia-3 5M + Elo/time experiment

This separate experiment generates a full Maia policy from pinned weights
and stores a feature extension alongside an earlier board checkpoint. For
`games_with_maia_stockfish.csv`, follow the [scored CSV guide](maia-stockfish-checkpoint.md).
The default workflow reads the exported probabilities and needs no live adapter.

The first experiment compares the original 318 LightGBM predictors with 345:
18 Maia policy/risk summaries, three ratings and six pre-move clock predictors.
Maia is frozen. Complete legal-move probabilities and heuristic per-move risks
are computed once, cached, and reused during LightGBM fitting and future tuning.
No Stockfish evaluations, Maia value-head outputs, observed moves, CPL, outcomes,
or current post-move clocks are predictors.

## Environment and provenance

Install the optional environment after approval:

```powershell
uv sync --extra cpu --extra dev --extra maia --locked
```

The lock pins official Maia source at
`1e13597c42d4858b7cfd7cfdae01e297263364b2` and CPU PyTorch 2.8.0 on Windows/Linux.
`src/chess_complexity/maia/upstream.json` records hashes of every upstream Python
file and the exact Hugging Face revision and weight SHA-256. The adapter rejects
source drift, missing/unexpected state keys, a different weight file, and illegal
or incomplete move vocabularies. It never silently downloads or substitutes weights.

Obtain `maia3-5m.pt` from the pinned model revision linked in
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md), keeping it under ignored
`results/new results/maia_weights/`. The approximately 21 MB checkpoint has
5,230,084 parameters. Download/install approval is separate from full augmentation.
Models, caches, datasets and generated results must not be published with the code.

## Approved pilot

```powershell
.venv/Scripts/python.exe -m chess_complexity.run_jobs start --config configs/maia_pilot.toml --mode maia-pilot --benchmark-minutes 30 --extraction-workers 12 --checkpoint "results/new results/model_runs/20260912_113554Z__feature_checkpoint" --baseline-run "results/new results/model_runs/20260912_182719Z__lightgbm" --outer-split-game-ids "results/new results/comparisons/20260912_113907Z_3ffec3aa__cpu_baselines/split_game_ids.csv" --maia-weights "results/new results/maia_weights/maia3-5m.pt"
```

The controller selects the lowest numeric game IDs within each *existing inner*
partition: 200 train, 20 calibration, 20 validation, retaining every checkpoint
row in those games. It validates the reference model, exact inner/outer split
hashes and parent checkpoint. Outer calibration/test games never enter the
extension or fitting tables. The supervisor's single deadline covers preparation,
extraction, both fits, evaluation, bootstrap and reload checks. The Windows Job
owns descendants; timeout kills the worker tree and records incomplete evidence.

The job directory contains `launch.json`, `status.json`, events and logs, plus
`maia_extension/` and `maia_comparison/`. A heartbeat only proves responsiveness;
use completed row counts in `progress.json`/events to assess extraction progress.

## Feature definitions and temporal alignment

- Policy: top-one probability, top-three/top-five mass, first-minus-second gap,
  entropy in nats, and entropy divided by log legal-move count (zero for one move).
- Move types: capture, check, quiet (neither capture nor check), promotion and
  castling masses. Categories overlap; they are not a probability partition.
- Risk: weighted mean/std, unsafe mass, positive opponent capture-exchange mass,
  allows-mate-in-one mass, risk of highest-probability move and minimum-risk mass.
  Ties for highest probability use ascending UCI order. Risk is the existing
  maximum of zero, positive opponent SEE capture gain, and mover hanging value
  after a candidate move; allowing mate in one overrides risk to 100.
- Ratings: mover, opponent and mover minus opponent, oriented by the current board.
- Clocks: existing base/increment, previous own clock, fraction of base and
  <=30/<=10-second flags. Missing clocks stay NaN; no invented initial clock.

One restricted-column CSV scan restores source rows omitted by base extraction.
FEN is shifted before context construction and each clock is shifted within its
own game/player. Maia receives up to seven earlier pre-move boards and the current
pre-move board, tokenized using upstream side-to-move orientation for each board.
Early history repeats the earliest available position using upstream padding.
The first raw source row has no known pre-move board; this unavailable earlier
history is padded. Gaps/duplicate source plies and checkpoint-key mismatches fail.

## Separate extraction, resume and benchmarking

```powershell
.venv/Scripts/python.exe -m chess_complexity --config configs/maia_pilot.toml extract-maia-features --checkpoint "<parent>" --baseline-run "<reference run>" --outer-split-game-ids "<outer split CSV>" --feature-extension "<new or incomplete sidecar>" --maia-weights "<pinned .pt>" --time-budget-minutes 30
.venv/Scripts/python.exe -m chess_complexity --config configs/maia_pilot.toml benchmark-maia --checkpoint "<parent>" --feature-extension "<completed sidecar>" --output "<new comparison directory>" --time-budget-minutes 10
```

To detach a comparison from the terminal while retaining the same controller,
use `run_jobs start --mode maia-benchmark --config configs/maia_pilot.toml
--checkpoint <parent> --feature-extension <completed sidecar> --benchmark-minutes 10`.
Direct Maia CLI commands also acquire the supervised workspace lock against
concurrent runs.

The full run uses the same controller with `--mode maia-full`; it selects all
19,955 existing inner-partition games and writes a new immutable extension.

Extraction defaults to pilot games. `--full` selects all reference inner games;
**a multi-hour augmentation requires separate approval after reviewing the pilot**.
Both commands require an explicit deadline. Resuming an extraction reuses the
sealed context scan and validated completed batches. Keep batch size, configuration,
parent, reference, scope, code and dependencies identical; otherwise create a new
sidecar. A hash mismatch is an error, never permission to overwrite completed data.
An interrupted uncommitted batch may be recomputed. Completed extensions are sealed
with file hashes, exact ordered game/ply identities, feature order, extraction code
hashes, parent identity, source evidence and upstream/runtime provenance.

The benchmark validates exact coverage, joins by ordered game/ply keys without
dropping rows, and verifies all original columns are unchanged. Both models reuse
the reference's resolved hyperparameters, seeds and sigmoid calibration method.
`runs.json` links completed model artifacts; `paired_metrics.csv` reports raw and
calibrated log loss, per-band AP/Brier, log-CPL RMSE and 500 paired game-bootstrap
percentile intervals (candidate minus baseline). Missing-band bootstrap AP
replicates are explicitly counted. `timings.csv` includes fit durations and peak
process memory; the second fit's process peak is cumulative, not isolated memory.
Each model runs existing fresh-process prediction parity checks. All unfavorable
metrics remain in the report. The pilot is a feasibility check, not acceptance.

The source CSV has no verified game-date range. Maia reports training on January
2023 through July 2025 games. Overlap cannot be excluded, so experiment outputs
are labeled **preliminary**, not independent generalization evidence.

## Saved inference

```powershell
.venv/Scripts/python.exe -m chess_complexity predict-fen --model-run "<candidate run>" --fen "<current FEN>" --mover-rating 2000 --opponent-rating 2100 --clock-seconds 45 --time-control 180+2 --allow-history-padding --format json
```

Supply `--preceding-fens` oldest first, ending strictly before current FEN. Shorter
than seven positions requires `--allow-history-padding`; output reports padding
and missing clocks. Ratings are required. Clock/time control can be absent and
retain NaNs as in training. `--maia-weights` relocates the same checked checkpoint.
The recorded Torch version and upstream source must match. Base-only model inference
remains compatible. `search-fens --feature-extension <relocated sidecar>` uses the
saved cached rows and checks its seal; it does not recompute Maia features.

## Runtime interpretation

### Balanced-run inference correction (2026-09-14)

Runs recommending `raw_prior_adjusted` use the saved calibration-to-training
prior ratio consistently in `predict-fen`, `search-fens`, and `predict_run`.
Sigmoid probabilities are not corrected a second time. Search reports identify
the probability type used for ranking. This changes inference, not the sealed
training metrics or models.

Standalone training embeds the Maia extraction settings and dependency
provenance in new run metadata. The first standalone runs omitted those fields;
inference recovers them from the original local sidecar after checking its saved
seal, identity checksum, and provenance-file hashes. Keep that sidecar available
for those historical runs. Upstream Maia source and weights are unchanged.

Only LightGBM is fitted/tuned. Adding 27 predictors is an 8.5% increase in columns;
0–25% extra fit time is a provisional allowance, not a guarantee. A future fixed
120-minute search can remain 120 minutes, potentially completing fewer trials.
The first material cost is cached preparation. Sum recorded batch inference and
tactical timings, and divide completed positions by end-to-end extraction time to
project the approximately 1.199 million-row augmentation. Include source scanning
and cache I/O; serial tactical work and CPU inference scaling are workload-dependent.
Changing the model, history inputs or feature definitions requires new augmentation.
