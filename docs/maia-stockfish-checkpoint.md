# Training from the scored Maia and Stockfish CSV

`configs/default.toml` selects the complete `data/games_with_maia_stockfish.csv`
export when you omit `--config`. Use
`configs/maia_stockfish_smoke.toml` for a 31-game check. Both presets read
the existing candidate probabilities and scores. Neither runs Maia or Stockfish.
The original move CSV workflow remains available through `configs/default_original.toml`.
It reconstructs pre-move boards from the preceding row's `FEN` in each game.
The scored export already supplies `pre_fen`.

## What the CSV contains

The [Stockfish script](../src/chess_complexity/data/process_maia_stockfish.py)
documents the columns in file order. Its output is the input to extraction.
The 399 CSV columns and 363 model inputs serve different purposes.

| CSV columns | Source and contents |
|---|---|
| 1–14 | Original move fields, including game identifiers, ratings, the move, post-move FEN, clock and observed CPL. |
| 15–135 | Additional fields from `games_with_maia_95.csv`, including `pre_fen`, ply, source split, retained and omitted mass, and up to 57 Maia move/probability pairs. |
| 136–399 | Stockfish status, independently scored Maia moves, up to five Stockfish candidates, played-move evaluation and engine settings. |

Stockfish first finds up to five candidate moves. It then scores each
distinct move across that list, the retained Maia moves and the played move.
The completed export used Stockfish 18 at depth 18. The stored top-five
order comes from the first search. Extraction uses the independent scores.
The [earlier Stockfish experiment](maia-stockfish-experiment.md) used a
different search budget and normalized the retained probabilities.

## Extract once, choose inputs at training time

The `[features]` section controls what the checkpoint stores. Leave it unchanged
when switching model inputs in `[training_features]`. Both presets extract
all 363 current-position inputs and leave history off. The default trains
with the 318 current-board features. The smoke preset trains with all 363.

| Input | Extraction switch | Training switch | Columns |
|---|---|---|---:|
| Current pre-move board | `use_fen` | `use_fen` | 318 |
| Time control and mover's pre-move clock | `use_clock` | `use_clock` | 6 |
| Stockfish evaluations and gaps | `use_eval_stats` | `use_stockfish` | 12 |
| Mover rating, opponent rating and difference | `use_ratings` | `use_ratings` | 3 |
| Retained Maia move summaries | `use_maia` | `use_maia` | 18 |
| Retained Maia probability in each candidate loss band | `use_maia_stockfish` | `use_maia_stockfish` | 5 |
| Omitted probability mass | Either Maia group | Either Maia group | 1 |

The two Maia switches are independent. Selecting both adds the omitted mass
once. To train on the board alone, keep `use_fen = true` and set every other
training switch to `false`. An omitted current-position switch uses the group
if available. History defaults to off.
This checkpoint already supplies ratings and probabilities, so leave out
`--feature-extension`.

`[features].fen_feature_groups` lists the 23 groups that produce the 318
board columns. `[features].checkpoint_filename` names the pickle inside
the new checkpoint directory. Pass the directory to `--checkpoint`.

Set `[training_features].use_history = true` to append features from earlier
boards in the same game. The preset's five previous positions add 535 columns
for 898 inputs with all groups enabled. Missing positions have an availability
flag of zero and missing feature values. See [training inputs](training-features.md)
for the history options.

## Small local check

Run these commands from the project root in an environment with the project
installed. Use the exact directory printed by extraction for `$checkpoint`.

```powershell
$config = "configs/maia_stockfish_smoke.toml"
python -m chess_complexity --config $config validate-config --require-data
python -m chess_complexity --config $config extract-features
$checkpoint = "results/new results/model_runs/<timestamp>__feature_checkpoint"
python -m chess_complexity --config $config train --checkpoint $checkpoint
```

For an approved full extraction, use the [supervised extraction command](../README.md#supervised-long-runs)
with `configs/default.toml`. Once it completes, use the full checkpoint for
[subsequent fits](training-features.md#compare-two-selections-on-the-same-positions).
You can change `[training_features]` and `[history]` between fits as long as
the required board groups are present. A change to the source, sampled
population, `[features]` settings or loss bands used to generate predictors
requires a new checkpoint. Each model records its switches and ordered inputs.

## Population and targets

The loader samples whole games separately from each original partition
using seed 42. A second seed, 43, selects calibration games exclusively from
the sorted source training IDs. The full preset keeps all 5,000 original
test games, reserves 2,000 training games for calibration and fits on 23,000.
The small preset uses 18, 8 and 5 games for training, calibration and test.
Saved splits must match the configured assignment.

Rows missing an initial pre-move board supply clock context only. A failed
Stockfish row with a valid board remains in the checkpoint for later history.
Training, calibration, evaluation, checkpoint search and explanation sampling
exclude these failed positions for every feature selection. A mover's clock
comes from that player's previous post-move clock. If unavailable it stays
missing. The current row's post-move clock never enters the predictors.

The original `CPL` determines both targets. The observed move and post-move
board are used to verify position transitions. Played-only scores, outcomes,
observed moves, game IDs and split flags are excluded from model inputs.

## What the candidate features mean

- The export retains a variable number of Maia moves covering at least 95%
  of the policy mass. The 18 `maia_retained_*` summaries use the original
  probabilities. Entropy is the retained contribution, scaled by the log of
  the legal move count for normalized entropy. The risk mean and spread use
  the retained weights, with the retained first moment as the center. Minimum
  risk is measured among retained moves. The top-two gap stays missing if only
  one move was retained and more legal moves existed.
- Stockfish candidate scores already use the mover's perspective. The 12
  evaluation features use the independently rescored top candidates, sorted
  by those scores with discovery order breaking ties. Centipawns convert to
  pawns and signed mate scores, including signed zero, map to ±50 pawns under
  the presets. Distances are preserved separately. There is no depth series
  in this export.
- For each retained move, loss is the best score across the union of Stockfish
  and retained Maia candidates minus that move's score. Each original move
  probability contributes to exactly one of the five configured bands. The
  five `maia_sf_probability_*` columns sum to retained mass.
  `maia_omitted_mass` stays separate. Their total is one within 0.000001.

## Prediction and provenance

Checkpoint search reads saved inputs directly. For `predict-fen`, models using
either Maia group or Stockfish statistics require `--scored-row` pointing to a
CSV with a header and one successful scored row matching `--fen`. Preserve
signed mate values and the original engine identity. For clock inputs supply
`--clock-seconds` before the move and `--time-control`. For rating inputs
supply both `--mover-rating` and `--opponent-rating` or include both Elo fields
in the row. Supply any board history with `--preceding-fens`, oldest first.

The checkpoint records the CSV SHA-256, engine identity and search limit.
The CSV does not identify its original Maia source revision, weight revision
or weight checksum. These fields remain unknown. The repository's
[Maia dependency pins](../src/chess_complexity/maia/upstream.json) describe
the separate live adapter. Importing the export does not modify any upstream
code or weights.
