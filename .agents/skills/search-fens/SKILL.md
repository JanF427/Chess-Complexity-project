---
name: search-fens
description: Rank high-risk chess positions within a completed model run's compatible feature checkpoint. Use for checkpoint search, not for scoring one supplied FEN or raw CSV extraction.
---

# Search FENs

Use this skill to rank positions already extracted into a compatible checkpoint.
It cannot search new games or positions outside that checkpoint.

Require a completed model run and its exact checkpoint. If model selection is
ambiguous, inspect completed-run metadata and ask the user to choose; never
silently choose the newest or best-looking run. Require a split unless one is
already established in the conversation.

Run `search-fens --model-run <path> --checkpoint <path> --split <train|calibration|test>`.
Default to `--top-n 20 --max-games 100` unless the user specifies bounds.

Explain that the overall ranking is the maximum probability across the four
error bands and does not weight severity. Report the searched population and
link the generated local output directory. If the user asks for unseen dataset
positions, explain that raw CSV search is deferred; do not begin extraction or
widen the search without authorization.
