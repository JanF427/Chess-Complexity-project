---
name: checkpoint
description: Resolve, validate, create, or version Chess Complexity feature checkpoints for extraction and downstream model workflows. Use for checkpoint requests; do not overwrite prior artifacts or start unapproved long extraction.
---

# Checkpoint

Use this skill for a named `$checkpoint` request or any request to use, inspect,
create, or update a Chess Complexity feature checkpoint.

## Resolve

Prefer a user-supplied path. Otherwise inspect checkpoint metadata below
`results/new results/model_runs/` and select the newest exact-compatible
checkpoint. Do not load pickle files merely to search. Report the selected path,
fingerprint, source identity, feature count, and sampling settings.

Read [the checkpoint contract](references/checkpoint-contract.md) when checking
compatibility or interpreting an update request.

If no exact match exists, report the mismatch and proposed extraction. Ask for
approval before an unbounded or potentially long extraction. A user-requested
bounded sample may be created directly.

## Update and downstream use

Treat an update as a new immutable checkpoint; never edit an existing artifact.
Feature-definition or population changes require explicit approval before
creating the new artifact. Use `extract-features --reuse-checkpoint <path>` to
validate and reload a selected checkpoint.

For a request to run a model, pass the resolved checkpoint to
`train --checkpoint <path>` or `benchmark-baselines --checkpoint <path>`.
Version 2 checkpoints record extractor source hashes and dependency versions.
Version 1 checkpoints are preserved but require new extraction for corrected
feature semantics. Saved M1-T03 model runs still load through `load_model_run`.
