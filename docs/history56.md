# History56

Run from the project root with the corrected target folder and the full stepwise job that created its game splits. Use the same input paths for both modes.

```powershell
python -m chess_complexity.run_jobs start --mode history56-smoke --config configs/history56.toml --feature-extension $targets --reference-run $stepwise --extraction-workers 1 --benchmark-minutes 1440
```

Use history56 after the twelve-game check. The single process uses a dedicated lock, unique result directory and below-normal priority on Windows. The source and existing jobs are read only. The history runner uses the configuration for paths only. It validates fingerprints against the prior run and never samples or resplits games.

Join history56.pkl on GameID and ply_number after checking successful status and the complete.json digest. Select the 56 names from history_manifest.json. history_plies is coverage metadata, capped at seven fully observed prior transitions. NaN records unavailable values, including SEE where there is no recapture. Excluded rows supply history but do not enter the output. The current move is consumed only after emission.

- T uses the most recent move. The opening is absent. On the first prediction only move details inferable from UCI and the resulting board are provided. Opened lines count stationary sliders gaining reach.
- U compares the current player's circumstances before and after the last move. Hypothetical mobility, safety, plausible choices and tactics are missing if the opponent was in check before moving. Attack map change counts changed squares for each color. Tactics are checks, promotions and forks of at least two non-pawns.
- V uses same-square recaptures and legal static exchange analysis. Capture streaks are lower bounds from fully observed transitions.
- W covers the last seven available decisions by both sides. Forcing moves are captures, promotions or checks. A demanding position has at least ten choices with fewer than half safe. The consecutive streak can exceed seven. These measures do not establish cognitive fatigue.
- X counts earlier positions using placement, turn, castling rights and legal en passant. Similarity is mean piece-square Jaccard overlap. Repeated moves and reversals compare successive turns by the same player. Persistent threats and defense edges span the previous transition.
- Y compares the player's previous move with the opponent's response using geometric attack and defense edges. Moving an attacker may change edge identity without changing the target. Forced relocation requires an attacked non-king piece with a safe escape and a profitable capture of it after every alternative.

Safety here approximates destination exposure using attacker cost, geometric defense and immediate gain. Plausible choices are safe captures, tactical moves or moves to the central four squares. These proxies differ from Board76's deeper reply search and attractiveness scoring. Counts should be interpreted within the history extension. No clock, rating, engine evaluation, human error label or teacher probability enters the predictors.
