# Project Roadmap

This roadmap turns the project phases into reviewable tasks. A task may move to
**Done** only after its evidence has been reviewed and accepted. Research
decisions remain the researcher's responsibility.

## Status overview

| Phase | Status | Reason |
| --- | --- | --- |
| 1. Research definition | Blocked | Licensing/privacy status, compute budget, formal acceptance criteria, and approval of the experiment protocol remain unknown. |
| 2. Active codebase foundation | Done | Active package, portable configuration and paths, logging, CLI surface, dependency metadata, and targeted tests exist. |
| 3. Data and feature pipeline | Not started | The active `extract-features` command remains a scaffold. |
| 4. Leakage-safe modeling core | Not started | Depends on Phase 3. |
| 5. Bounded end-to-end validation | Not started | Depends on Phases 3 and 4. |
| 6. Legacy-baseline reproduction | Not started | Requires researcher approval and bounded validation first. |
| 7. Controlled experiments | In review | A read-only legacy-evidence comparison is the Session 3 representative task. It does not advance the active modeling pipeline. |
| 8. Inference and position analysis | Not started | Depends on a validated active model run. |
| 9. Research hardening | Not started | Ongoing after bounded workflows exist. |

## Task cards

### P1-T01 - Approve the research protocol

- **Goal:** Define the primary use case, population, metrics, minimum improvement, calibration requirement, compute budget, licensing/privacy position, and acceptance authority.
- **Input:** `PROJECT.md`, data provenance, and researcher decisions.
- **Output:** A researcher-approved experiment and acceptance protocol.
- **Definition of Done:** The protocol resolves every Phase 1 unknown and identifies the permitted first experiment.
- **Status:** Blocked.
- **Dependencies and approvals:** Researcher approval is required; no modeling decision may be inferred.

### P2-T01 - Establish the active codebase

- **Goal:** Provide a portable package and stable workflow surface outside `legacy model/`.
- **Input:** Project contract and existing repository layout.
- **Output:** `src/chess_complexity/`, `configs/`, tests, logging, result paths, and reserved commands.
- **Definition of Done:** Package imports, configuration validates, canonical output directories initialize, and targeted tests pass.
- **Status:** Done.
- **Evidence:** `README.md`, `configs/default.toml`, package tests, and commits through `8cd8e86`.
- **Dependencies and approvals:** Phase 1 decisions are not required for scaffolding.

### P3-T01 - Validate and stream the source schema

- **Goal:** Validate the CSV schema and read a selected population in chunks without loading the full source unnecessarily.
- **Input:** Approved population rules, source CSV, and feature configuration.
- **Output:** Schema report, deterministic population selection, and chunked reader.
- **Definition of Done:** Compatible schemas load reproducibly; missing or incompatible source/configuration combinations fail clearly.
- **Status:** Not started.
- **Dependencies and approvals:** Requires P1-T01 before selecting a scientific population or changing feature definitions.

### P3-T02 - Build reusable feature checkpoints

- **Goal:** Produce pre-move FEN, clock, evaluation, and positional features once per compatible extraction configuration.
- **Input:** Validated selected rows and approved feature settings.
- **Output:** Versioned checkpoint, feature manifest, source/population fingerprint, and validation metadata.
- **Definition of Done:** A compatible checkpoint reloads; incompatible dataset or feature settings are rejected.
- **Status:** Not started.
- **Dependencies and approvals:** Depends on P3-T01 and approved extraction settings; full extraction requires bounded validation and any required compute approval.

### P4-T01 - Add leakage-safe targets and splits

- **Goal:** Construct capped log-CPL and exclusive CPL-band targets, game-disjoint splits, feature-order controls, and leakage tests.
- **Input:** Compatible feature checkpoint and approved target/split policy.
- **Output:** Target builder, split artifacts, ordered feature manifest, and automated leakage checks.
- **Definition of Done:** Tests prove target exclusivity, split disjointness, stable feature order, and prohibited-predictor exclusion.
- **Status:** Not started.
- **Dependencies and approvals:** Depends on P3-T02; target or split-policy changes require researcher approval.

### P5-T01 - Run bounded end-to-end validation

- **Goal:** Exercise extraction/loading, splitting, training, calibration, evaluation, artifact reload, and failure paths on a small approved population.
- **Input:** P3 and P4 implementation plus a bounded configuration.
- **Output:** Timestamped validation artifacts and traceable counts.
- **Definition of Done:** The workflow completes without unhandled errors and produces every required artifact.
- **Status:** Not started.
- **Dependencies and approvals:** Depends on P4-T01; must remain bounded.

### P6-T01 - Reproduce the legacy baseline

- **Goal:** Reproduce the approved 24,000-game legacy baseline and explain differences against saved evidence.
- **Input:** Validated active workflow, approved population, split seed, CPL bands, and feature configuration.
- **Output:** Reproduction report with metrics, split hashes, feature manifest, runtime, and resource usage.
- **Definition of Done:** Differences are evidenced and reviewable.
- **Status:** Not started.
- **Dependencies and approvals:** Depends on P5-T01 and explicit approval for the substantial run.

### P7-T01 - Compare archived feature-ablation runs

- **Goal:** Describe whether removing `center_pawn_structure`, `king_adjacent_hanging`, and `game_progress` changed held-out results in an existing archived comparison.
- **Input:** The designated baseline and candidate legacy run directories plus the `compare-model-runs` skill.
- **Output:** Local comparison report under `results/new results/comparisons/`.
- **Definition of Done:** Both runs are validated; split, configuration, feature, regression, classification, calibration, and missing-evidence checks are reported; no scientific acceptance is claimed.
- **Status:** In review.
- **Dependencies and approvals:** Read-only; does not require training approval. Human review is required before marking Done or publishing conclusions.

### P8-T01 - Add compatible inference

- **Goal:** Score a single valid FEN and search saved data for high-risk positions using the saved feature order and calibration artifacts.
- **Input:** Validated active model run and inference request.
- **Output:** Reproducible prediction or search result with model identity and warnings.
- **Definition of Done:** FEN validation, missing-input warnings, and model/feature provenance are present.
- **Status:** Not started.
- **Dependencies and approvals:** Depends on a validated active model run.

### P9-T01 - Harden reproducibility and reporting

- **Goal:** Improve tests, audit documentation, subgroup/error analysis, interpretability, and concise run reporting.
- **Input:** Completed bounded workflows and review findings.
- **Output:** Expanded tests and reusable audit reports.
- **Definition of Done:** A collaborator can audit data, split, features, model, calibration, and results for a bounded run.
- **Status:** Not started.
- **Dependencies and approvals:** Ongoing; any new scientific conclusion remains subject to researcher review.
