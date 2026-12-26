# Maia-weighted Stockfish quality probabilities

This guide covers a separate experiment using a cached full Maia policy
and a fixed Stockfish node budget. For `games_with_maia_stockfish.csv`, use
the [default scored CSV workflow](maia-stockfish-checkpoint.md). That export
uses depth-18 searches. Its band features keep the original probabilities
and record omitted mass separately. The 30-second clock filter below applies
only to the experiment on this page.

`extract-maia-stockfish-features` creates a sealed sidecar from a completed Maia
extension. By default it evaluates the smallest set of moves covering **95% of
Maia's cached legal-move probability**, using **500,000 nodes per candidate**.
Moves are ranked by decreasing probability, with UCI order breaking ties. It
assigns each move's loss from the best evaluated candidate to the existing CPL
band. The observed move, its CPL and
its post-move evaluation are not read by this workflow.

The five feature values are probabilities **conditional on the evaluated moves**:
each band's retained Maia mass is divided by the total retained mass. They sum
to one. Each sealed batch records original and conditional move probabilities,
the selected UCIs, legal-move count, retained mass, and omitted mass. The omitted
tail is not assigned an invented quality band. An omitted engine-best move can
change the loss reference, so truncation drift can exceed the omitted mass.

Each candidate is made on a copy of the board and searched independently, with
a fresh UCI game token clearing search state before the next candidate. Scores
are converted back to the original mover's perspective. Mate scores use the
project's fixed +/-50-pawn conversion, without mate-distance adjustments.
Loss is calculated in integer centipawns before conversion to pawns, so exact
CPL-band boundaries are preserved.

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
.venv/Scripts/python.exe -m chess_complexity.run_jobs start --config configs/maia_pilot.toml --mode maia-stockfish-pilot --benchmark-minutes 30 --extraction-workers 12 --maia-extension "<completed Maia extension>" --stockfish-engine "C:\Users\Jan\Desktop\Chess\stockfish\stockfish-19-universal\stockfish\stockfish-windows-x86-64-universal.exe" --stockfish-nodes 500000 --stockfish-stability-nodes 1000000 --stockfish-policy-mass 0.95 --stockfish-hash-mb 256 --pilot-positions 50
```

The pilot samples 50 eligible inner-training positions with seed 42, without
reading labels. It then uses the first ten sampled positions in saved game/ply
order for two checks:

- Same selected moves at 1,000,000 nodes: isolates search-budget drift.
- All legal moves at 500,000 nodes: isolates selection/normalization drift.

`pilot_report.json` reports these comparisons separately, including per-band
mean and overall maximum absolute probability drift, total variation distance, paired
candidate score drift, band changes, depth, mate count, probability coverage,
timing, and a full-extraction runtime estimate. The ten-position checks are
diagnostics, not an acceptance test. Do not start a full sidecar until reviewing
this report. All reports and caches stay local.
After an interrupted extraction resumes, elapsed time describes only its final
session and the full-run estimate is omitted, rather than extrapolated from
cached work.

The extraction CLI uses `--nodes` and `--policy-mass`; the supervisor uses
`--stockfish-nodes`, `--stockfish-policy-mass`, and `--stockfish-stability-nodes`.
Set policy mass to `1` for an all-legal-move reference. The stability budget must
exceed the pilot budget. Selection settings, search method, source checksum and
engine identity are part of the version-2 resume contract; use a new output
directory for old all-move caches or changed settings. Maia source files consumed
by extraction are checked against their seal before deserialization. Completed
sidecars can be loaded without recomputing candidates or overwriting their seals.
