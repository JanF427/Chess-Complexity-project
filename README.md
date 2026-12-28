# Chess Complexity and Move-Error Risk

Active Python codebase for studying how chess-position complexity relates to
centipawn loss (CPL) and move-error risk.

Original project code is licensed under **AGPL-3.0-only**; see [LICENSE](LICENSE)
and [third-party notices](THIRD_PARTY_NOTICES.md). Third-party terms are preserved.

The [default configuration](configs/default.toml) reads
`data/games_with_maia_stockfish.csv`. It extracts **363 inputs** into one reusable
checkpoint. The first LightGBM fit uses **318 board features**. To train a second
model on the same positions, change `[training_features]` and reuse that checkpoint.

The active implementation lives under `src/chess_complexity/`. The previous
implementation under `legacy model/` is comparison evidence and must not be
modified as part of active development.

## Current status

As of 26 December 2026, Stockfish scoring is complete. A 31-game check covered
extraction, training, calibration and prediction on 1,272 positions. The full
30,000-game feature extraction and training are pending review of the feature
definitions. The completed CSV is the input to extraction. It contains 399
source columns and does not yet contain the 318 derived board features.

## Setup

Python 3.11 or newer is supported. The reference development environment is
64-bit Python 3.12 managed by [uv](https://docs.astral.sh/uv/).

```powershell
uv python install 3.12
uv sync --extra cpu --extra dev --locked
```

The ignored `.venv` is created automatically. The `cpu` extra adds FLAML,
SHAP, LightGBM, and CatBoost to the existing scientific stack, including
pandas, python-chess, scikit-learn, XGBoost, and Optuna. The default project
configuration remains CPU-only; this setup does not enable GPU execution.

## Extract once and choose model inputs

If you already have the scored CSV, place it at `data/games_with_maia_stockfish.csv`. You can skip
the Lichess import and Stockfish scoring sections. Extraction uses the saved
probabilities and evaluations without running either engine or loading Maia weights.

In [configs/default.toml](configs/default.toml), `[features]` controls which
columns extraction saves. The independent switches in `[training_features]`
control which columns the regressor and classifier use in each run.

| Input | `[features]` | `[training_features]` | Columns |
|---|---|---|---:|
| Current pre-move board | `use_fen` | `use_fen` | 318 |
| Clock and time control | `use_clock` | `use_clock` | 6 |
| Stockfish evaluations and gaps | `use_eval_stats` | `use_stockfish` | 12 |
| Mover and opponent ratings and difference | `use_ratings` | `use_ratings` | 3 |
| Retained Maia move summaries | `use_maia` | `use_maia` | 18 |
| Retained Maia probability by loss band | `use_maia_stockfish` | `use_maia_stockfish` | 5 |
| Omitted Maia probability mass | Either Maia group | Either Maia group | 1 |
| **All current-position inputs** | | | **363** |

Both Maia groups share one omitted-mass column. With the default board-only
selection, setting just `[training_features].use_maia = true` gives 337 inputs.
Leave the extraction settings unchanged between fits.

For board history, set `[training_features].use_history = true`. The trainer
reads earlier boards from the same game in the checkpoint. The six groups
in `[history].historical_fen_feature_groups` give 106 values and one availability
flag per position. Five previous positions add 535 columns, giving 853 with
the board alone or 898 with every group. Missing positions have a zero flag
and missing values. See [training examples](docs/training-features.md).

### Check the workflow on 31 games

Run these commands from the project root. The [smoke preset](configs/maia_stockfish_smoke.toml)
trains with all 363 inputs and history off. Replace the checkpoint placeholder
with the directory printed by extraction.

```powershell
$config = "configs/maia_stockfish_smoke.toml"
uv run --locked --extra cpu --extra dev chess-complexity --config $config validate-config --require-data
uv run --locked --extra cpu --extra dev chess-complexity --config $config extract-features
$checkpoint = "results/new results/model_runs/<timestamp>__feature_checkpoint"
uv run --locked --extra cpu --extra dev chess-complexity --config $config train --checkpoint $checkpoint
```

### Train on the full export

The full preset preserves the 5,000 original test games. It reserves 2,000
of the 25,000 source training games for calibration and fits on 23,000.
The 35 failed scores can supply board history. All feature selections exclude
them from fitting and evaluation. See the [scored CSV guide](docs/maia-stockfish-checkpoint.md)
for candidate definitions, target construction and split checks.

After approval, follow [Supervised long runs](#supervised-long-runs) to create
the full checkpoint. Wait for completion, then use its directory for each fit.
The smoke checkpoint covers a different sample.

```powershell
$fullCheckpoint = "results/new results/model_runs/<full-timestamp>__feature_checkpoint"
uv run --locked --extra cpu --extra dev chess-complexity train --checkpoint $fullCheckpoint
```

Each fit saves a new directory. Check its `feature_columns.csv` and
`split_game_ids.csv` before comparing models. The [original move CSV preset](configs/default_original.toml)
and [separate Maia extension experiment](docs/maia-experiment.md) remain available
for earlier workflows.

## Build a move CSV from Lichess games

The optional [Lichess importer](src/chess_complexity/data/lichess.py) is an
independent implementation of the workflow in
[PhilipposMichaelides's processing script](https://github.com/PhilipposMichaelides/chess-complexity-and-errors/blob/9625f2d8b8d01e562e9887fade8e29732e514727/process_lichess_data_stockfish.py).
It runs separately from extraction and training. Use an installed Stockfish
executable on `PATH`, set `STOCKFISH_PATH`, or edit `ENGINE_PATH`.

Open `src/chess_complexity/data/lichess.py` and edit the **CONFIGURATION**
section at the top. Set either `LOCAL_SOURCE_FILES` or `SOURCE_URLS`. Both
lists start empty to prevent accidental downloads. For a quick local check,
use a small 3+0 Lichess PGN with Site, TimeControl, WhiteElo and BlackElo
headers. Set `LIMIT = 2`, `MIN_ELO = 0`, `EXCLUDE_FIRST_FULL_MOVES = 0`
and `DEPTH = 4`. Relative input paths start at the project root.

Use **Run Python File** in your editor or run this command from the project root.

```powershell
python src/chess_complexity/data/lichess.py
```

Command-line options override the settings for one run. An explicit
`--source` or `--month` replaces both input lists.

```powershell
python -m chess_complexity.data.lichess --source data/sample.pgn --limit 2 --min-elo 0 --exclude-first-full-moves 0 --depth 4 --variations 2
python -m chess_complexity.data.lichess --help
```

For an approved download, the following command fetches the **entire monthly
archive** from the [Lichess database](https://database.lichess.org/#standard).
Even with a small game limit, this can take tens of gigabytes. New downloads
are checked against [Lichess SHA-256 checksums](https://database.lichess.org/standard/sha256sums.txt)
before caching under `data/lichess/archives/`. Later runs reuse the local file.

```powershell
python -m chess_complexity.data.lichess --month 2026-01 --limit 2
```

- List multiple months after `--month` or local `.pgn` and `.pgn.zst` files
  after `--source`. The limit counts unique eligible games across inputs.
  Use `--skip-csv` to skip Site URLs already in another CSV's GameID column.
- Defaults match the reference selection of 3+0 games with both ratings at
  least 2200, skipping the first 10 full moves and accepting up to 120,000
  games. Use `--base-minutes 3 5 --increment-seconds 0 2` to select multiple
  controls. Passing either option without values removes that filter.
- Stockfish defaults to one worker, one thread, 256 MiB hash, depth 18,
  five variations and 60 seconds per search. Set `--workers` for parallel
  games and `--extra-depths 6 10 14 18` for optional pre-move scores.
- Each run creates `data/lichess/<timestamp>/moves.csv` and saves
  `progress.log`, `processing_report.txt` and `report.json` in
  `results/new results/logs/lichess/<timestamp>/`. Failed runs retain
  any partial CSV with a `.part` suffix. Existing datasets stay untouched.

The CSV stores FEN, clock and White's evaluation after each move.
`Eval_Var*` and `Eval_Depth*` come from the position before that move.
CPL is the mover's loss in pawns, floored at zero, with mate scores mapped
using 10,000 centipawns. The existing loader uses the first retained row of
each game to reconstruct the next position, so a one-row game contributes
no training positions.

## Score an existing Maia CSV with Stockfish

This optional step produces the scored CSV. Skip it when using the completed
export. A fresh full run replaces the existing output on completion.

[process_maia_stockfish.py](src/chess_complexity/data/process_maia_stockfish.py)
reads `data/games_with_maia_95.csv` by default. It uses
the predictions already in that file. No PGN downloads or Maia weights are needed.
Edit the configuration at the top of the script. Set `ENGINE_PATH` to the
Stockfish executable and `MAIA_CSV` to the dataset. For a fresh run, set
`RESUME_RUN = None`. A named resume folder must belong to an unfinished run.
The script rejects a folder with a completed report. `PILOT_POSITIONS = None`
selects the full dataset. To score just the first 100 training rows with
`maia_status=ok`, set `PILOT_POSITIONS = 100` before launch.
The script accepts no command-line arguments. Use **Run Python File** or run it
from the project root.

```powershell
python src/chess_complexity/data/process_maia_stockfish.py
```

The 32 workers share each batch of up to 500 rows, taking one row at a time.
Adjust `NUM_WORKERS` and `BATCH_SIZE` in the script to suit the machine.
Each worker uses a single Stockfish process
with one thread and a 256 MiB hash table to evaluate that row's candidates
in sequence. The script saves the batch in source order before continuing.

The script counts selected rows before starting the engines. During scoring,
the terminal progress bar shows completed rows, percentage, rows per second,
time left and the estimated finish date and time on the local machine. The
count includes rows with missing context or failed analysis. Each checkpoint
adds a summary to `progress.log`, which also works when terminal output is
redirected. On resume, the bar includes verified rows and estimates speed
from new work only. The final CSV export starts after scoring reaches 100%.

For each position, MultiPV 5 determines the Stockfish ranking. The script
combines these moves with every retained Maia move and the human move,
then searches each distinct resulting position once with MultiPV 1.
Both stages use the same fixed depth, set by `DEPTH = 18` in the script.
Each search has a 120-second watchdog. If Stockfish hangs or exits, the
worker closes that engine and retries the entire position once using a new
process at the original depth. A second failure leaves that row's score
fields blank with `stockfish_status=failed`. Recovery events include the
game and ply in `progress.log`. Other workers continue processing their rows.
The CSV records the requested depth in `sf_limit_value` and the achieved depth
and node count for each candidate when available.
The separate searches can yield a different score order. The `sf_top_move_N`
slots keep the original discovery order.

A full run processes both saved splits
in source order, preserving original columns, probabilities and identifiers.
The `maia_*`, `sf_top_*` and `played_*` score fields use the original mover's
perspective. Values are signed centipawns (`cp`) or signed mate distances
(`mate`). The CSV also records search depth, nodes, engine version, checksum
and settings. Missing context and failed rows have an explicit `stockfish_status`
and empty score cells. The played move and its scores are outcomes and must
stay out of pre-move predictors.

Pilots write `data/games_with_maia_stockfish_pilot.csv`. Full runs write
`data/games_with_maia_stockfish.csv`. Each mode replaces only its own CSV
after assembling the new file. The source `data/games_with_maia_95.csv`
stays unchanged.

Each run keeps `manifest.json`, `checkpoint.sqlite3`, `progress.log` and
`report.json` in `results/new results/logs/maia_stockfish/<run-name>/`.
To resume an interrupted run, set `RESUME_RUN` to the log folder name in
quotes and run the file again. Keep the data, engine, code and other settings
unchanged. The script reuses completed batches and retries the interrupted
batch. Set `RESUME_RUN = None` before starting a new run.

## Other commands

```powershell
uv run --locked --extra cpu --extra dev chess-complexity workflow-status
uv run --locked --extra cpu --extra dev chess-complexity --config configs/default.toml validate-config --require-data
uv run --locked --extra cpu --extra dev chess-complexity --config configs/default.toml init-results
```

The first example uses a board-only model. The two benchmark examples
use earlier move CSV presets and require their own matching checkpoints.
The classification strategy comparison expects exactly 19,955 outer
training games. The new full preset has 23,000 and cannot use that comparison.

```powershell
uv run --locked --extra cpu chess-complexity predict-fen --model-run "results/new results/model_runs/<model-run>" --fen "<FEN>"
uv run --locked --extra cpu chess-complexity search-fens --model-run "results/new results/model_runs/<model-run>" --checkpoint "results/new results/model_runs/<checkpoint>" --split test --top-n 20 --max-games 100
uv run --locked --extra cpu --extra dev chess-complexity --config configs/smoke_m1_t04a.toml benchmark-baselines --checkpoint "results/new results/model_runs/<checkpoint>" --time-budget-minutes 15
uv run --locked --extra cpu --extra dev chess-complexity --config configs/m1_t04a_23955_games.toml benchmark-classification-strategies --checkpoint "results/new results/model_runs/<checkpoint>" --outer-split-game-ids "results/new results/comparisons/<t04a>/split_game_ids.csv" --time-budget-minutes 15
```

Without installing the package, use the source tree directly:

```powershell
$env:PYTHONPATH = "src"
python -m chess_complexity workflow-status
```

`predict-fen` scores any valid non-terminal standard-chess position using the
exact FEN features recorded by a completed model run. A clock-enabled model also
requires `--clock-seconds` and `--time-control`. Scored CSV models using
Stockfish or either Maia group require a matching `--scored-row` CSV. For a
smoke model, supply one successfully scored row with both Elo values, the
pre-move clock in seconds and the time control. The row's `Clock` is the
post-move value. See [prediction inputs](docs/environment/M1-T08.md) for
ratings, history and a complete command.

`search-fens` scores an explicit, compatible checkpoint and limits the work to
the selected saved split. It writes timestamped local CSV and provenance files
under `results/new results/fen_search/`. Its overall ranking is the maximum of
the four error-band probabilities, so it does not weight error severity.

`extract-features` writes a timestamped immutable checkpoint under
`results/new results/model_runs/`. Reuse one only with an exact source and
extraction-configuration match:

```powershell
chess-complexity --config configs/maia_stockfish_smoke.toml extract-features --reuse-checkpoint "results/new results/model_runs/<checkpoint>"
```

`benchmark-baselines` compares fixed dummy, linear, tree, LightGBM, CatBoost,
and XGBoost CPU baselines using one immutable checkpoint and game split. Its
reported latency measures warmed prediction on precomputed feature rows.
Single-FEN scoring also includes the time to construct features.

LightGBM is the provisional default baseline with a multiclass classifier.
`train --classification-strategy one-vs-rest` is currently supported for
LightGBM and saves five binary model scores plus a row-normalized five-column
probability interface. `benchmark-classification-strategies` compares it with
the multiclass strategy on a game-disjoint inner split derived only from the
saved outer training games. Raw and sigmoid-calibrated results are both saved;
outer calibration and test games remain reserved for later final evaluation.

Checkpoint version 2 fixes hanging-material perspective, retains clock history
before dropping rows, and uses the previous recorded Lichess clock without adding
the increment twice. During check, hypothetical opponent move-based features are
missing (`NaN`); static features remain available. A turn-flipped checked board
is not a valid chess position. Passed-pawn file scanning was verified and is
unchanged. Version 1 checkpoints are preserved but require new extraction for
these corrected semantics; saved M1-T03 models remain loadable.

The suite budget includes isolated checkpoint preparation, all family workers,
and fresh-process reload verification. Each worker reads the same prepared data
and game split, without rehashing the source CSV. The comparison includes whole
worker elapsed time, stage timings, process peak working set, both prediction
latencies, raw/calibrated metrics and curves, warnings, and identity hashes.
Process termination and final report writing may add a small shutdown overhead
after the deadline. Per-run elapsed time ends after reload verification; the
suite's worker elapsed time also includes final metadata sealing and publication.
Prepared data is retained locally in the comparison directory for auditability.

Calibration fits only on calibration games, with no implicit five-fold minimum.
Undefined band ranking metrics carry an explanation. Each saved run includes
ten held-out feature rows (or fewer on tiny tests) and expected predictions for
fresh-interpreter verification. These are generated local artifacts, never source.

## Supervised long runs

For an approved long run, use the controller rather than launching independent
extractors and checkpoint watchers. It snapshots configuration, records the actual
controller PID and resources, prevents duplicate supervised runs with an OS lock,
and records the completed checkpoint path. On Windows its worker tree is
terminated if the controller exits.

For the full scored CSV, run **extraction only** so you can select the inputs
before training. The launcher requires a benchmark budget even in extract mode.
That budget does not limit extraction time.

```powershell
.venv/Scripts/python.exe -m chess_complexity.run_jobs start --config configs/default.toml --mode extract --extraction-workers 8 --benchmark-minutes 360
```

The returned directory under `results/new results/logs/run_jobs/` contains
`status.json`, `events.jsonl`, `stdout.log`, `stderr.log`, and an immutable config
snapshot. Read `status.json` again after the launching command exits to confirm
that its heartbeat and phase counts advance. The printed launcher PID may be
an idle Windows virtual-environment redirector; use the controller PID in status
and inspect its process tree before diagnosing or stopping a run.

Check the completed job's `status.json` for `checkpoint` and use that exact
directory in [the training command](#train-on-the-full-export).
Progress includes hashing, candidate processing, pre-move validation, completed
feature rows and checkpoint writing.
The feature ETA covers only that phase. A heartbeat alone does not prove that
feature rows are advancing. Extraction uses bounded batches while preserving
feature values and original row order; worker count is excluded from checkpoint
compatibility.

Omitting `--mode` selects `extract-benchmark`, which proceeds directly to the
baseline benchmark. In that mode, pass `--checkpoint <exact-compatible-path>`
to skip extraction and benchmark an existing checkpoint. After launcher changes,
`--mode probe --benchmark-minutes 1` checks child processes and heartbeat without
processing data. The project procedure is `.agents/skills/start-run/SKILL.md`.

The controller does not enable automatic retries or notifications. A failed run
keeps its logs and prevents downstream training; inspect its error before a new
attempt. Long-run authorization is still required by the project contract.

For `--mode classification-strategy-benchmark`, both `--checkpoint` and
`--outer-split-game-ids` are required and must exist before launch. This mode
reports regression fit, classifier fit, calibration, evaluation, serialization,
and verification stages, including each binary class for one-vs-rest.
Strategy run metadata identifies scoring as `inner_validation`; its saved
`split` describes the actual inner assignment (the historical `test` label in
split CSVs denotes inner validation for these runs). New reload checks cover
raw and calibrated probabilities, including independent one-vs-rest scores.
Older artifacts remain readable and are not rewritten by these checks.

## T-05 LightGBM tuning

T-05 searches LightGBM regression and multiclass classification parameters with
three game-disjoint folds inside the saved inner training partition. It does not
use the inner calibration/validation or outer calibration/test games for search.

```powershell
.venv/Scripts/python.exe -m chess_complexity --config configs/m1_t05_lightgbm_tuning.toml train --checkpoint "results/new results/model_runs/20260912_113554Z__feature_checkpoint" --automl flaml --time-budget-minutes 60 --outer-split-game-ids "results/new results/comparisons/20260912_113907Z_3ffec3aa__cpu_baselines/split_game_ids.csv" --inner-split-game-ids "results/new results/comparisons/20260912_131045Z_9c05c9d6__lightgbm_classification_strategies/inner_split_game_ids.csv"
```

The original representative CFO run is retained as historical evidence. It
stopped regression early after interpreting a temporary empty FLAML suggestion
as completion. The follow-up comparison corrects that handling, supplies the
fixed baseline to each searcher, enables time-cost-aware CFO behavior, and
reuses duplicate parameter proposals rather than refitting them.

```powershell
.venv/Scripts/python.exe -m chess_complexity --config configs/m1_t05_cfo_vs_random.toml benchmark-tuning-methods --checkpoint "results/new results/model_runs/20260912_113554Z__feature_checkpoint" --outer-split-game-ids "results/new results/comparisons/20260912_113907Z_3ffec3aa__cpu_baselines/split_game_ids.csv" --inner-split-game-ids "results/new results/comparisons/20260912_131045Z_9c05c9d6__lightgbm_classification_strategies/inner_split_game_ids.csv" --tuning-fold-game-ids "results/new results/comparisons/20260912_150640Z_f2ca1938__lightgbm_tuning/tuning_fold_game_ids.csv" --time-budget-minutes 120
```

The supervised equivalent uses `--mode tuning-method-benchmark` with the same
checkpoint and three split arguments. It runs CFO and random search sequentially:
20 minutes each for regression and 40 minutes each for classification, then
fits fixed, CFO-selected, and random-selected final models on the same inner
partitions. Outputs are inner-validation evidence only.

## T-07 SHAP explanations

`explain-models` accepts one or two compatible inner-validation LightGBM runs.
The two-run example requires the same checkpoint, targets, feature order and
saved inner split. Use separate reports for different feature selections that
meet the inner-validation requirements. The example samples 1,000
inner-validation move rows with seed 46, retains missing feature values, and
uses raw, tree-path-dependent TreeSHAP values for log-CPL and each raw class
score. It writes a timestamped local HTML report, CSV tables, sampled keys,
predictions, and compressed SHAP arrays under `results/new results/explanations/`.

```powershell
.venv/Scripts/python.exe -m chess_complexity --config configs/m1_t07_shap_explanations.toml explain-models --model-runs "results/new results/model_runs/20260912_182556Z__lightgbm" "results/new results/model_runs/20260912_182719Z__lightgbm" --checkpoint "results/new results/model_runs/20260912_113554Z__feature_checkpoint"
```

The report compares rankings without choosing a winning model. Its prediction
tables distinguish the additive raw outputs from displayed raw and calibrated
probabilities; correlated features may share attribution, and the explanations
describe model behavior rather than causes of move errors.

## Tests

Run the project checks in the locked CPU environment:

```powershell
uv lock --check
uv pip check
uv run --locked --extra cpu --extra dev pytest
uv run --locked --extra cpu --extra dev ruff check tests/test_cpu_environment.py
```

Large source datasets and generated artifacts remain local and ignored by Git.
New model outputs will use timestamped directories under
`results/new results/model_runs/`; FEN-search outputs and logs are saved under
the same active-results root.
