# Balanced population extraction

The training population selects 200,000 positions per existing CPL category using
seed 42 and known pre-move clocks of at least 30 seconds. The saved outer
calibration/test game assignments are excluded from selection. All available
source plies of selected games remain in the complete-game CSV for Maia history.
Some source games begin after the opening; retained context is all history
available in the source, not a claim that the CSV contains every game from move 1.

`python -m chess_complexity.data.sparse --source <complete-game CSV> --split
<saved split CSV> --output <new sparse CSV>` reconstructs chronological pre-move
FENs and clocks across chunk boundaries and retains marked rows. It refuses
overwrite, fails on missing context/clocks or incorrect training counts, and
writes source/output checksums, retained splits and population counts.

The local v2 population contains 1,000,000 balanced training rows and 181,450
eligible outer calibration/test rows. Seven assigned holdout games have zero
eligible rows: two calibration and five test games. They retain their original
assignments in the full split file and population manifest. The sparse file has
389,545 represented games (385,552 train, 1,998 calibration, 1,995 test).

The extraction config reads only the sparse CSV for positional features.
`[data].maia_context_csv` points at the complete-game CSV for the later Maia
history scan. Context identity is included in the checkpoint extraction
fingerprint. The base has 318 positional predictors; the Maia extension provides
its existing ratings and clock columns without duplicating base columns.
The selector, pre-FEN and raw outcomes are never predictors.

Launch `run_jobs start --config configs/balanced_maia_full.toml --mode extract
--extraction-workers 12 --benchmark-minutes 360` after bounded verification.
`extract` creates the positional checkpoint only; it does not automatically
start Maia inference, tuning, training, or evaluation. The benchmark budget does
not impose a deadline on this extraction mode. Use the generated retained split
explicitly for downstream preparation, never a new random outer split. The
existing Maia benchmark's reference-run contract still needs a compatible
balanced inner-development setup before this new population can be trained.

Because the training rows are balanced while the calibration and test rows keep
their natural frequencies, raw model probabilities have a 20%-per-class prior.
Before reporting category probabilities, estimate the natural class prior from
the calibration games and apply prior correction:

`p_natural(k|x) ∝ p_balanced(k|x) * pi_natural(k) / 0.2`

Keep raw balanced probabilities in the report, compare them with the prior-
adjusted probabilities on the untouched test games, and do not assume sigmoid
calibration improves them. Prior correction is a population adjustment, not a
new hyperparameter search.

Validation covers actual chess transitions and Maia history equivalence across
chunk boundaries, missing clocks, context config parsing, checkpoint reload,
and supervised launcher behavior. Data and generated artifacts stay local.
