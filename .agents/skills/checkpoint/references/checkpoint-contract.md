# Checkpoint Contract

Feature checkpoints are immutable directories under
`results/new results/model_runs/`. Each contains a pickle artifact,
`checkpoint_metadata.json`, `feature_columns.csv`, and
`feature_group_manifest.json`.

An exact match requires the checkpoint version, source identity, extraction
fingerprint, pickle SHA-256, and ordered feature manifest to match. The source
identity includes the CSV SHA-256, size, modification timestamp, and header.
The extraction fingerprint includes sampling, seed, enabled feature groups, and
optional clock/evaluation settings; it intentionally excludes model targets,
splits, logging, and worker count.

Version 2 additionally fingerprints the extractor source files and NumPy, pandas,
and python-chess versions. It corrects hanging-material perspective and clock
history, and marks hypothetical opponent move features unavailable during check.
Version 1 feature checkpoints must not be used with corrected extraction semantics;
preserve them as prior evidence. Existing saved model runs remain loadable.

When a request calls for a different source, sampling population, feature
definition, or optional extraction setting, preserve the existing checkpoint
and create a new timestamped directory only after the required approval.
