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

When a request calls for a different source, sampling population, feature
definition, or optional extraction setting, preserve the existing checkpoint
and create a new timestamped directory only after the required approval.
