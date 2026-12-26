# Choose inputs for training

Edit `[training_features]` in [configs/default.toml](../configs/default.toml)
to choose inputs for both the regression and classification models.
The default extracts 363 current-position inputs and starts with the 318
board features. Leave `[features]` unchanged when reusing the checkpoint.
Each `train` command creates a new model run.

## Compare two selections on the same positions

Start with a completed [scored CSV checkpoint](maia-stockfish-checkpoint.md)
from the full preset. The 31-game check has its own preset and checkpoint.
For the first fit, leave only `use_fen` enabled in `[training_features]`.

```powershell
$checkpoint = "results/new results/model_runs/<timestamp>__feature_checkpoint"
python -m chess_complexity train --checkpoint $checkpoint
```

For the second fit, change `use_maia` to `true` in the same section.
The resulting selection uses 337 columns, including the 18 retained Maia
summaries and one omitted-mass column.

```toml
[training_features]
use_fen = true
use_maia = true
use_ratings = false
use_clock = false
use_stockfish = false
use_maia_stockfish = false
use_history = false
```

Use the first run's `split_game_ids.csv` to verify that the second run uses
the same game assignments. Replace the placeholder with the first run's
directory. The model run and checkpoint are separate directories.

```powershell
$firstRun = "results/new results/model_runs/<timestamp>__lightgbm"
python -m chess_complexity train --checkpoint $checkpoint --split-game-ids "$firstRun/split_game_ids.csv"
```

Set a switch to `true` to require its columns, or `false` to exclude them.
Omitting a current-position switch uses the group whenever available.
History requires an explicit `use_history = true`. Training rejects an empty
selection, unknown switches and requested groups that are unavailable.

| Enabled training switches in the scored workflow | Inputs |
|---|---:|
| `use_fen` | 318 |
| `use_fen`, `use_maia_stockfish` | 324 |
| `use_fen`, `use_clock`, `use_ratings` | 327 |
| `use_fen`, `use_stockfish` | 330 |
| `use_fen`, `use_maia` | 337 |
| `use_fen`, `use_clock`, `use_ratings`, `use_maia` | 346 |
| All current-position groups | 363 |

These counts assume every unlisted switch is explicitly off. Either Maia
group includes `maia_omitted_mass` once. The combined loss-band group
works independently of the direct Maia and Stockfish summaries.

## Reuse the original board checkpoint with a separate Maia extension

This section applies only to the earlier full-policy experiment. The
scored CSV already contains its candidate data and rejects `--feature-extension`.
Use [configs/default_original.toml](../configs/default_original.toml) for
the original move CSV defaults and the matching experiment preset for saved
splits. The historical [23,955-game configuration](../configs/m1_t04a_23955_games.toml)
accounts for the 45 sampled games without usable pre-move positions.
Start with a compatible 318-column board checkpoint, its complete Maia
extension and the same saved split for every run. The extension stores 18 Maia
features, three ratings and six clock features. The base checkpoint must have
`[features].use_clock = false` when using this extension to avoid duplicate
clock columns. Use the actual paths and matching experiment config.

```text
chess-complexity --config <experiment.toml> train --checkpoint <checkpoint> --feature-extension <extension> --split-game-ids <split_game_ids.csv>
```

Keep `use_fen = true` and `use_stockfish = false` for these four examples.

| Experiment | use_maia | use_ratings | use_clock | Columns |
|---|---|---|---|---:|
| A. Board | false | false | false | 318 |
| B. Board and Maia | true | false | false | 336 |
| C. Board, ratings and clock | false | true | true | 327 |
| D. All four groups | true | true | true | 345 |

Compare C and D to measure the added value of Maia with the same direct rating
and clock inputs. Maia itself always uses ratings when estimating move
probabilities. Turning off `use_ratings` removes only the three direct predictors.
For A you can omit the extension entirely. For C the extension supplies the
cached context, and single-position prediction requires no Maia weights or history.

The base checkpoint can also provide clock features on its own.
`use_stockfish` controls evaluation statistics extracted with
`[features].use_eval_stats`. Single-FEN prediction of those statistics is
available for scored CSV models with `--scored-row`.
The fixed `benchmark-maia` comparison expects its original configuration without
training switches. FLAML tuning accepts base checkpoint groups only.

## Add previous positions

History is off by default. Edit the existing sections in your experiment
TOML. This example keeps only the current board and five earlier positions.

```toml
[training_features]
use_fen = true
use_clock = false
use_stockfish = false
use_ratings = false
use_maia = false
use_maia_stockfish = false
use_history = true

[history]
previous_positions = 5
same_player_only = false
use_all_features = false
historical_fen_feature_groups = [
  "mobility", "checks_king_danger", "direct_threats",
  "move_safety", "choice_difficulty", "sound_tactics",
]
```

Each previous position contributes 106 board features with these groups, plus
one availability flag. Five positions add 535 columns. A 318-column board
checkpoint therefore gives 853 inputs before any Maia, rating or clock columns.

- Set `same_player_only = false` for the previous 1, 2, 3, 4 and 5 half-moves.
  Set it to `true` for the previous 2, 4, 6, 8 and 10 half-moves. Each historical
  board uses its own side to move for `own_*` and `opp_*` features.
- Choose any extracted FEN groups in `historical_fen_feature_groups`. Setting
  `use_all_features = true` ignores that list and uses every board group in
  the checkpoint. Clock, rating, Maia, evaluation and target columns are
  excluded from history. You can turn off current-position board inputs with
  `[training_features].use_fen = false` while keeping history enabled.
- The trainer appends history in order from nearest to oldest. For example,
  `prev_2_available` is 1 when the exact position two half-moves earlier exists
  in the same game. Otherwise it is 0 and the other `prev_2_*` values are
  missing. This also applies at the start of games and to sparse checkpoints.
  Earlier rows can supply history even if excluded by the training row filter.
  For full coverage use a checkpoint containing consecutive positions. The
  trainer does not scan a separate game archive to fill gaps.
- For `predict-fen`, supply `--preceding-fens` followed by quoted, consecutive
  FENs for both sides, oldest first, ending immediately before the current FEN.
  For five same-player decisions supply ten preceding FENs. Shorter histories
  produce missing slots and the result reports their ply offsets. For
  scored CSV models, the exported Maia probabilities are already fixed.
  Only the [live Maia adapter](maia-experiment.md) uses up to seven previous
  positions and its separate padding rules to generate a new policy.

## Verify a run

Check `identities.training_features` in the run's `training_config.json` for
the resolved switches, `identities.history` for enabled history settings, and
`feature_columns.csv` for the exact order. Prediction,
checkpoint search and SHAP validation use the saved selection. Runs created
before these switches were added retain their original full feature order.
