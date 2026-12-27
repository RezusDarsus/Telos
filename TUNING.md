# How many updates should each learner get? · tuning protocol

Written before any tuning seed was run. Simulation only. This stage chooses settings. It does not test whether skills help, and its success rates must not be quoted as the result of a comparison.

## Why

The [five-arm study](MECHANISM.md) found that discovery lost mostly because search displaced gradient updates. More updates alone recovered most of the gap, so both learners may be undertrained at one update per five steps. A comparison made there could mislead in either direction.

## Settings

| Factor | Levels |
|---|---|
| Learner | `primitive` (no search, no skills), `reuse` (searches, executes skills, stores search steps in replay) |
| Updates | 1, 2, 4 or 8 per five simulator steps |
| Steps per stage | 1,800 (1×) or 5,400 (3×), over the same six stages |

Thirty tuning seeds, 500 through 529, run all 16 settings. Development seed 96 is excluded. Success is measured on 50 warehouse maps per seed after the last stage, with a frozen greedy policy. None of these seeds may appear in the final study.

## What is held equal

- Both learners follow one schedule: after `n` non-calibration steps they have made `level × (n // 5 − 12)` updates. Search steps count. Any updates that fall due during search run when that search ends.
- `reuse` therefore makes exactly as many updates as `primitive` at every setting. This differs slightly from the five-arm study's `reuse` arm, which averaged 2,058 updates against 2,133.
- Search limits stay at 420 screening and 780 discovery steps per stage at both budgets. At 3× the search is therefore a smaller share of the budget. That is intended: it asks whether skills pay once their cost is spread over more practice.
- Replay holds 40,000 transitions, enough for a whole 3× run. The original 24,000 would discard the first warehouse stage at 3×. At 1× nothing was ever discarded, so this changes nothing there.
- Learning rate, network, exploration range and target refresh (every 120 updates) are unchanged.

At 1× steps and level 1, `primitive` must reproduce the five-arm study's saved record exactly.

## Choosing

For each step budget, choose the single update level with the highest mean success averaged over both learners. An exact tie goes to fewer updates. One shared level keeps update counts equal in the final study and gives neither learner a private advantage. The report also shows each learner's own best level. If those differ from the shared choice, the final protocol must say so.

The highest of several noisy means overstates its true value, so the final study uses fresh seeds. There is no interim analysis or early stopping. An interrupted run may resume, since each run is determined by its seed and setting.

## Run

```powershell
.venv/Scripts/python.exe -m embodied.tuning results/tuning-dev --development
.venv/Scripts/python.exe -m embodied.tuning results/tuning --workers 5
.venv/Scripts/python.exe -m embodied.tuning results/tuning --report-only
```

Repeating the second command resumes an interrupted run if the protocol and code are unchanged.
