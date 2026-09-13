# Maia-weighted Stockfish quality probabilities

`extract-maia-stockfish-features` creates a sealed sidecar from a completed Maia
extension. It evaluates every legal move from the pre-move board, assigns its
loss from the best candidate score to the existing CPL band, and weights each
band by Maia's cached legal-move probability. The observed move, its CPL and
its post-move evaluation are not read by this workflow.

The workflow requires the official Stockfish 19 Windows x86-64 universal build.
On the Ryzen 7 9700X it automatically selects the fastest supported instruction
set. The seal records its SHA-256, UCI banner, NNUE identifier, node budget,
single engine thread and hash size. One Stockfish process is used per position;
the pilot runs up to twelve positions concurrently.

All experiments in this series retain only rows with a known pre-move clock of
at least 30 seconds. This describes a new population and must not be compared
directly with all-clock results.

Run the bounded pilot through the supervised controller:

```powershell
.venv/Scripts/python.exe -m chess_complexity.run_jobs start --config configs/maia_pilot.toml --mode maia-stockfish-pilot --benchmark-minutes 30 --extraction-workers 12 --maia-extension "<completed Maia extension>" --stockfish-engine "C:\Users\Jan\Desktop\Chess\stockfish\stockfish-19-universal\stockfish\stockfish-windows-x86-64-universal.exe" --stockfish-nodes 100000 --stockfish-hash-mb 256 --pilot-positions 50
```

The pilot also re-evaluates the deterministic first ten selected positions at
500,000 nodes. `pilot_report.json` reports band-probability drift and timing.
Do not start a full engine sidecar until reviewing this report.
