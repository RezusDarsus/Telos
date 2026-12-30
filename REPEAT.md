# Does the search find more than repeated forward motion? · protocol

Written after every earlier study was read, and before any learner was trained on the seeds below. Simulation only.

## What was known when this was written

- The saved policies of the [final study](FINAL.md) were inspected. Of the skills that discovery accepted, 342 of 566 (60%) at 10,800 steps and 319 of 455 (70%) at 32,400 contain only the forward command. The most common skill is forward five times, followed by forward three times.
- Running skills helped slightly in the training simulator and hurt in [MuJoCo](CROSSCHECK.md). Learners whose usable skills were all forward repeats showed the same pattern.

Discovery may therefore offer little beyond repeating one command. This study gives a learner two such repeats from the start, without any search.

## Arms

| Arm | Skills | Searches |
|---|---|---|
| `primitive` | None | No |
| `reuse` | Found by discovery, as in the final study | Yes |
| `given` | Forward three times and forward five times, from the first step | No |

All arms follow the final study's curriculum, budgets and update schedule, so update counts are identical at each budget: 10,800 steps with two updates per five steps, and 32,400 with one. The two given skills may start in any state and are never screened, replaced or blocked. `given` spends every step after calibration on ordinary training, and its network treats a given skill exactly as it treats a discovered one.

`given` differs from `reuse` in three ways: what the skills are, when they may start, and the absence of search. The comparison asks whether the whole discovery procedure is worth more than a trivial alternative. It does not separate those three parts.

## Seeds and tests

Training seeds 1000 to 1399 have not been used by any study. Every frozen policy is tested on 50 new warehouse maps per seed, the same maps in both simulators, as in the MuJoCo comparison. Policies receive the mobility reading measured in the training simulator.

**Reproduction check.** Before the main run, `primitive` and `reuse` are retrained for seeds 600, 733 and 866 at both budgets. Their training records and their tests in both simulators must match the saved ones exactly, or the study stops.

## Questions

Each question has four planned contrasts: two budgets in two simulators. Each contrast gets a 95% interval and an interval adjusted for four (98.75%).

1. **Is discovery worth more than given repeats?** `given` minus `reuse`. This is the main question.
2. **Do given repeats help at all?** `given` minus `primitive`.
3. **Do the earlier results repeat on new learners?** `reuse` minus `primitive`. The final study and the MuJoCo comparison found −1.2 and −0.2 points on these kinds of maps in the training simulator, and −6.7 and −5.9 in MuJoCo.

| Adjusted interval for question 1 | Reading |
|---|---|
| Entirely below zero | Discovery is worth more than given repeats |
| Entirely above zero | Given repeats are worth more than discovery |
| Includes zero, within ±5 points | No more than a small difference |
| Anything else | Unresolved |

For question 3, a result counts as repeated in MuJoCo if the adjusted interval lies entirely below zero, and in the training simulator if it lies within ±5 points.

**Secondary, unadjusted.** The effect of skills on minus off in the same policies, for `reuse` and `given`, in both simulators. The contents of the discovered skills, how often skills run, and the hand-written controller are described, not tested.

## Analysis

The training seed is the unit of analysis, and arms are paired by seed. Intervals are percentile intervals from 20,000 bootstrap samples of whole seeds (NumPy seed 7294). "Resolved" means that the adjusted interval excludes zero, and "small" that it lies within ±5 points.

In the MuJoCo comparison, paired differences had standard deviations of about 27 points at the smaller budget and 20 at the larger one. With 400 seeds, that gives 80% power for differences of about 4.5 and 3.3 points at the adjusted level.

All seeds are retained. There is no interim analysis or early stopping of the study. An interrupted run may resume. Development seed 96 is excluded. The paper will report the results whatever they show, and earlier results will stay as they were.

## Run

```powershell
.venv/Scripts/python.exe -m embodied.repeat results/repeat-dev --development
.venv/Scripts/python.exe -m embodied.repeat results/repeat --workers 6
.venv/Scripts/python.exe -m embodied.repeat results/repeat --report-only
```
