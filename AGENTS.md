# Project Operating Contract

## Orientation

- Read `PROJECT.md` before planning or performing meaningful work.
- Read `PROJECT_LAYOUT.md` before choosing files or directories.
- Inspect relevant current files and saved evidence before proposing changes.
- Treat `legacy model/` as read-only comparison evidence. Do not add new implementation code there or modify it unless the user explicitly requests a legacy change.
- Surface missing, conflicting, or unclear information instead of inventing it.

## Working Principles

- Record the upstream code revision, weight revision and checksum for every Maia dependency.
- Document any Maia code or weight modification, including its description and date. Mark
  modified upstream source files with prominent change descriptions and dates; keep a
  modification log for weights. An adapter using unmodified upstream files should say so.
- Review and update applicable license notices and obligations when Maia integration or
  upstream material changes. Preserve third-party copyright and license terms; this does
  not authorize relicensing third-party material.

- Prefer the smallest sufficient solution and make only task-scoped changes.
- Preserve unrelated user work.
- Keep games disjoint across train, calibration, and test splits.
- Check for target leakage and feature-order drift.
- Avoid loading the multi-gigabyte CSV datasets when headers, samples, or saved run artifacts are sufficient.
- Verify results before reporting completion.

## Project Map

- `PROJECT.md` - project purpose, scope, boundaries, and evidence requirements
- `PROJECT_LAYOUT.md` - folder and workflow overview
- `legacy model/` - previous implementation and archived snapshots; reference only
- `data/` - large local source datasets; never publish or modify in place
- `results/new results/` - active generated models, metrics, logs, and analyses; never publish by default
- `results/legacy results/` - archived generated models, metrics, logs, and analyses; never publish by default
- `.agents/skills/` - reusable project procedures

## Tools and Skills

- Use local file and command tools for project work.
- Use `$compare-model-runs` when comparing two completed model runs.
- Use the Spreadsheets capability when a structured workbook output is requested.
- Use the GitHub publish workflow for task-scoped code changes after local verification.

## GitHub Automation

- Target repository: `JanF427/Chess-Complexity-project`.
- The user has granted standing approval to publish each completed, verified, user-requested repository change to this private repository without asking for another push confirmation.
- After verifying a change, automatically inspect the diff, create or continue a task-specific `agent/<description>` branch, stage only task-related files, commit, push, and open or update a draft pull request against `main`.
- This automation applies to task-scoped source, test, documentation, and configuration changes. It does not authorize publishing excluded data, generated results, model artifacts, secrets, or unrelated work.
- When Git reports dubious ownership in the Codex Windows sandbox, use the per-command override `git -c safe.directory=C:/Users/Jan/Desktop/Chess_AI_project ...`; do not weaken global Git safety settings without approval.
- Never push directly to `main`, merge a pull request, mark it ready, publish a release, or make the repository public without explicit approval.
- Never upload `data/`, `results/`, `tmp/`, secrets, credentials, local environment files, trained model binaries, or unrelated user changes.
- If local Git, GitHub CLI authentication, the remote, or repository permissions are unavailable, report the blocker instead of claiming the change was uploaded.

## Boundaries and Approvals

Ask before:

- Starting a long training or Stockfish job
- Downloading large datasets or installing dependencies
- Changing CPL bands, populations, feature definitions, split policy, or evaluation criteria
- Deleting, overwriting, or moving source data or prior results
- Modifying the legacy implementation
- Publishing data, models, conclusions, releases, or merging GitHub changes

## Definition of Done

Before reporting completion:

- Re-check the original request and confirm the requested output exists.
- Run proportionate checks or tests.
- Confirm project constraints and ignore rules were respected.
- Inspect the final diff and ensure it contains only task-scoped files.
- For repository changes, report the branch, commit, draft pull request, and validation result; if publishing is blocked, state why.
- Report remaining uncertainty or unresolved issues.
