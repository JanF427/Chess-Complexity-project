# Checkpoint Contract

Feature checkpoints are immutable directories under
`results/new results/model_runs/`. Each contains a pickle artifact,
`checkpoint_metadata.json`, `feature_columns.csv`, and
`feature_group_manifest.json`.

An exact match requires the checkpoint version, source identity, extraction
fingerprint, pickle SHA-256, and ordered feature manifest to match. The source
identity includes the CSV SHA-256, size, modification timestamp, and header.
The extraction fingerprint includes the sample size, sampling mode, game pool
seed, extracted board groups and optional clock and evaluation settings.
For `source_format = "maia_stockfish"` it also records the scored extractor
file hashes, all `[features]` settings (including the checkpoint filename),
the total game count and the original test game count. When extraction enables
`use_maia_stockfish`, it includes the names and bounds of the five loss bands
because they determine the saved candidate probability columns.

The training feature switches and board history settings do not affect
extraction. A run can select any available groups and build history from
the stored board columns. The calibration seed, decision thresholds,
regression cap, logging and worker count are outside the extraction fingerprint.
Training separately validates the target settings and game assignments.

Use the matching preset for checkpoint reuse. The default 30,000-game
checkpoint and the 31-game smoke checkpoint cover different games. A scored
checkpoint already contains its selected Maia groups and cannot take a
separate `--feature-extension`.

Version 2 additionally fingerprints the extractor source files and NumPy, pandas,
and python-chess versions. It corrects hanging-material perspective and clock
history, and marks hypothetical opponent move features unavailable during check.
Version 1 feature checkpoints must not be used with corrected extraction semantics;
preserve them as prior evidence. Existing saved model runs remain loadable.

When a request calls for a different source, sampling population, feature
definition, or optional extraction setting, preserve the existing checkpoint
and create a new timestamped directory only after the required approval.
