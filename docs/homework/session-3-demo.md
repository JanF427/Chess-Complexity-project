# Session 3 Screen-Share Demo Script

Use a screen share rather than slides. Open `PROJECT.md`, `PROJECT_LAYOUT.md`,
`AGENTS.md`, `ROADMAP.md`, this task-loop record, the local comparison report,
the terminal, and the Git history before starting.

## 10-minute walkthrough

| Time | Screen and message |
| --- | --- |
| 0:00-1:00 | **Project.** Explain that the project studies the relationship between pre-move chess-position complexity and centipawn loss/error-risk probabilities. State that it is research tooling, not a live chess assistant. |
| 1:00-2:15 | **Structure.** Show `src/chess_complexity/`, `configs/`, `tests/`, `data/`, active results, and the read-only `legacy model/` evidence. |
| 2:15-3:15 | **Harness.** Show the project contract and agent rules: portable paths, no raw-data modification, split/leakage safeguards, approval gates, and the available comparison skill. |
| 3:15-4:15 | **Roadmap.** Show phase statuses, including Phase 1 research blockers, Phase 2 completion evidence, and why the selected read-only comparison is not a substitute for active Phase 3 work. |
| 4:15-8:15 | **One task loop.** Show the human-selected P7-T01 task, the skill instructions, baseline/candidate assignment, the local report, evidence checks, and why no models or datasets were loaded. |
| 8:15-9:15 | **Current result.** Show the report's comparability assessment and representative metric deltas. State that the report is descriptive and does not select a scientifically acceptable model. |
| 9:15-10:00 | **Next steps.** State the need for Phase 1 approval before population/model decisions, then return to Phase 3 schema and checkpoint work. |

## Commands to show

```powershell
$env:PYTHONPATH = "src"
& "C:\Users\Jan\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m unittest discover -s tests -v
& "C:\Users\Jan\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m chess_complexity workflow-status
git log --oneline --decorate -8
```

## Q&A prompts

- **Why did you compare old runs before implementing the new pipeline?** It is
  a read-only, bounded task that demonstrates the agent loop without bypassing
  research or compute approvals.
- **How did you avoid leakage or overclaiming?** The report checked identical
  game splits and test positive rates, used held-out test metrics, and reports
  no composite winner or acceptance claim.
- **Why is `training_config.json` important?** It is the preferred provenance
  record. Its absence is explicitly reported rather than inferred.
- **What happens next?** Obtain the unresolved Phase 1 decisions, then build
  Phase 3 schema validation and compatible feature checkpoints.

## Rehearsal checklist

- Keep the walkthrough to 10 minutes; do not open large datasets or models.
- Show the task-loop record before the local report so human direction is clear.
- Describe limitations before interpreting any numerical difference.
- End by showing that P7-T01 is **In review**, not scientifically accepted.
