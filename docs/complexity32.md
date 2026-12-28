# Validation experiments for human chess complexity

Run from the root with a completed 13-model reference, the recovered Board76 directory and the completed History56 directory. Use only trusted local pickle files. The reference launch record locates the original export and corrected targets. The two extensions must share its keys and frozen game split.

```powershell
python -m chess_complexity.run_jobs start --mode complexity32-smoke --config configs/complexity32.toml --reference-run $previous --feature-extension $board --history-extension $history --extraction-workers 12 --benchmark-minutes 360
```

Use complexity32 for the full run after the bounded check. The comparison uses the reference parameters and splits. The runtime config supplies data paths and CPU settings. The training roster of 22,500 in the outer config includes the 2,500 games reserved for validation. The separate lock prevents duplicate complexity jobs. Check resources before launching alongside other work.

| Series | Purpose |
| --- | --- |
| E01–09 | A baseline, individual L through Q additions, all handcrafted static features, then new groups alone |
| E10–17 | Add T through Y separately to E08, then assess all history and history alone |
| E18–24 | Add R, S and both to E08 and E16, then assess both alone |
| E25–32 | Ratings, clocks and both with E08 and E16, then both with E23 and context alone |
| H08, H16 | Repeat E08 and E16 on train and validation rows with seven observed previous transitions |

RQ6 concerns time pressure within the high-rated population. Ratings are covariates. The two time-control settings are constant. All models use natural class frequencies. No direct engine columns enter the new feature lists. Include only names from the model feature manifest when reloading.

Each run saves validation predictions in validation_keys.csv order, with the extra full_history_validation_indices.npy restriction for H08 and H16. Predictions are raw multiclass probabilities and capped losses in pawns. Score log loss, multiclass Brier, macro F1, average precision, 10-bin expected calibration error, MAE and RMSE on validation only. The training audit lists missingness, observed ranges and exact duplicates. The correlation screen uses at most 20,000 training rows and an absolute correlation threshold of 0.995.

Paired intervals use 1,000 game-level bootstrap draws with replacement, preserving all positions in each sampled validation game. Deltas are candidate minus baseline. Negative loss deltas and positive AP deltas favor the candidate. The intervals describe variation across games for these fitted models. They do not account for model selection, training-seed variability or multiple comparisons. Smoke mode uses ten draws only to exercise the code.

## Direct Maia and Stockfish additions

Use the same command with mode direct4-smoke and add --baseline-run $complexity32 pointing to the completed full complexity32 run. Use direct4 for the full comparison. Keep --reference-run pointed at the 13-model run. The full comparison reuses E31 and M09 predictions on matching validation keys.

| Model | Features added to E31 | Total |
| --- | --- | --- |
| E33 | B and D, direct Maia summaries | 483 |
| E34 | E, Stockfish evaluations over the combined candidate set | 471 |
| E35 | B, D and E together | 495 |
| E36 | H, Maia-weighted Stockfish losses | 469 |

E34 can reflect Maia through candidate selection. E36 replaces the other direct additions with H. M09 has a different feature set and serves as a separate benchmark.
