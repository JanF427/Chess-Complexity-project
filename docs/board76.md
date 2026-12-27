# FEN feature extension and teacher distillation

From the repository root, use the same local export, corrected target directory and completed full stepwise run for both modes. Use trusted local files only.

```powershell
python -m chess_complexity.run_jobs start --mode board76-smoke --config configs/board76.toml --checkpoint $export --feature-extension $corrected --reference-run $stepwise --extraction-workers 12 --benchmark-minutes 4320
```

After the bounded check, use mode `board76`. The time budget is checked at progress updates. For recovery, pass the previous Board76 job directory as `--baseline-run`. Only checksum-verified move batches with matching manifests are reused. Distillation starts again. Use the job directory printed by the launcher. Wait for a complete controller status and verify the checksum in complete.json before consuming board76.pkl. Join on GameID and ply_number. The original columns stay in their own export.

## What the columns measure

- L summarizes activity, development from the back rank, newly attacked squares, rescue and king pressure. Mobility counts legal moves from the moved piece's square under a hypothetical immediate second turn, clearing en passant. Centralization uses distance from the board center.
- M counts exclusive geometric defense of attacked pieces. Pins are flagged separately. Chains stop at the first repeated square. A broken chain here means multiple dependent pieces lost their last defender.
- N measures apparent material gain versus same-square exchange gain, attacks that abandon defense and possible counterplay. Intermediate checks and captures are candidate replies away from the destination after a capture. These are opportunities, not proofs of forced tactics.
- O uses zero detected net tactical loss as the safety criterion. Retreat is movement toward the home rank. Quiet excludes checks and captures. Scarcity means at most two safe moves.
- P checks replies for capture exchanges, promotion and mate. Each check with one to four evasions also gets an extension through the best defense against the next capture. Delay measures additional loss over the immediate estimate. Mate uses a risk sentinel of 100. Quiet threats beyond the search horizon can be missed.
- Q uses equally weighted visible traits plus up to one point for immediate gain. Plausible moves score at least 1.5, highly attractive moves at least 3. Entropy uses softmax and natural logarithms. Ties for top attractiveness share the risk estimate. These thresholds are hypotheses.
- R estimates move preference from the product of predicted retention probability and exponentiated predicted log probability conditional on retention, normalized over all legal moves. Counterintuitive means a retreat or reduced centralization.
- S weights predicted capped loss and five predicted band probabilities by R. The score reference is the best of the evaluated candidates. Missing teacher scores are unknown. Estimates for unevaluated moves extrapolate from a selected set. They are not engine evaluations.

## Data boundaries

Only corrected keys select rows. Outcome fields, candidate ranks, teacher coverage and evaluations are excluded from move predictors. Three folds split training games with the frozen reference seed. Fold -1 models train on all training games for reserved partitions and later inference. Reserved rows have no teacher labels in the move arrays. The input population already reflects the earlier engine-based eligibility filter.

Each batch CSV stores position keys, fold, legal move count and 60 features. The NPZ contains concatenated legal moves in UCI order, MOVE descriptors, folds and separate teacher arrays (Maia probability and capped loss in centipawns). Use cumulative counts for offsets. The final extension adds 16 predictions in pawn and probability units. Fidelity metrics cover only observed labels on out-of-fold training games. They do not measure error prediction on held-out humans.

At inference, call describe(fen) and infer with the four saved fold -1 boosters and one move count. No Maia or Stockfish execution is required. The supplied data do not establish the upstream Maia revision or weight hash. No upstream code or weights are loaded or modified by this workflow.
