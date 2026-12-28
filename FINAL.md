# Do discovered skills help once training is fair? · final protocol

Written after [tuning](results/tuning/REPORT.md) and before any final seed was run. Simulation only. No result here is evidence about hardware.

## Question

At update levels tuned for both learners, does discovering skills improve warehouse return over primitive-only learning, and does any difference come from executing the skills?

## Arms

| Arm | Searches | Search steps enter replay | Executes skills |
|---|---|---|---|
| `primitive` | No | n/a | No |
| `reuse` | Yes | Yes | Yes |
| `unused` | Yes | Yes | Never, in training or testing |

All arms follow the [tuning protocol](TUNING.md)'s update schedule, search limits, curriculum and evaluation, so update counts are identical at each setting. `unused` admits skills and pays for screening them, but its controller never sees one. `reuse` minus `unused` therefore isolates being able to execute skills. `unused` minus `primitive` is the net effect of spending steps on search when those steps are kept for learning.

## Settings

Tuning chose one level per step budget. Each learner's own best level matched the shared choice.

| Steps per stage | Updates per five steps | Updates per learner |
|---|---:|---:|
| 1,800 (1×) | 2 | 4,266 |
| 5,400 (3×) | 1 | 6,453 |

## Analysis

The outcome is success over 50 warehouse maps per seed after the last stage, with a frozen greedy policy. The training seed is the unit of analysis. Arms are paired by seed.

Four primary contrasts, in percentage points:

1. `reuse` minus `primitive` at 1×
2. `reuse` minus `primitive` at 3×
3. `reuse` minus `unused` at 1×
4. `reuse` minus `unused` at 3×

Intervals are percentile intervals from 20,000 bootstrap samples of whole seeds (NumPy seed 7294). Each primary contrast gets a 95% interval and a Bonferroni-adjusted 98.75% interval.

- **Resolved** means the adjusted interval excludes zero.
- **Small** means the adjusted interval lies entirely within ±5 points, the smallest difference treated here as practically useful. A contrast can be both resolved and small.
- Anything else is reported as unresolved, not as no effect.

Secondary contrasts carry unadjusted 95% intervals: `unused` minus `primitive` at each budget, and the hand-written reactive controller minus `primitive` and minus `reuse` at each budget. Skill admissions and calls are described, not tested.

Success rates from tuning are not pooled with these. The highest of several noisy tuning means is biased upward, and the tuning gaps (+4.7 and +3.6 points, neither resolved) were seen before this protocol was written.

## Sample size

Paired differences in tuning had standard deviations of 17.7 points at 1× and 15.1 at 3×. The study uses 400 seeds, 600 through 999. At a standard deviation of 18, this gives 80% power for a 3.0-point difference at the adjusted level under a normal approximation. An earlier plan named 200 seeds. The number was raised before any final seed ran, because the chosen settings train quickly.

All seeds are retained. There is no interim analysis or early stopping. An interrupted run may resume. Development seed 96 is excluded.

## Run

```powershell
.venv/Scripts/python.exe -m embodied.final results/final-dev --development
.venv/Scripts/python.exe -m embodied.final results/final --workers 5
.venv/Scripts/python.exe -m embodied.final results/final --report-only
```
