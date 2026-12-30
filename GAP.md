# Where does the remaining gap come from? · protocol

Written after every earlier study was read, and before any learner below was trained. Simulation only.

## What was known when this was written

- With skills switched off, discovery's policies still trail primitive learners in MuJoCo. The paper left the cause open.
- The final study also trained `unused`, a learner that searches and stores its search steps but never runs a skill. A new look at the saved MuJoCo tests of seeds 600 to 999, averaged over both budgets, gave `unused` − `primitive` = −3.9 points (95% interval −5.5 to −2.3) and discovery with skills off − `unused` = +0.3 (−0.9 to +1.5). In the training simulator the values were −2.8 and +0.3. This was an exploratory analysis. It suggests that the gap comes from searching and not from training with skills.
- In the [five-arm study](MECHANISM.md), adding updates to discovery recovered most of its loss. The reverse test, removing updates from a primitive learner, was never run.

## Part A. The remaining gap

All learners use the final study's curriculum, budgets and update schedule, so update counts are identical at each budget: 10,800 steps with two updates per five steps, and 32,400 with one. Every test here uses single commands only.

| Learner | Searches | Search steps enter replay | May run skills in training | Seeds trained here |
|---|---|---|---|---|
| `primitive` | No | None exist | No | None, saved results |
| `reuse`, skills off in the test | Yes | Yes | Yes | None, saved results |
| `unused` | Yes | Yes | No | 1000 to 1399 (600 to 999 are saved) |
| `discard` | Yes | No | No | 600 to 1399 |

`discard` is `unused` with one change: its search steps are thrown away. It practices as little as `unused` and makes as many updates as `primitive`.

Each policy is tested on the 50 warehouse maps per seed that the saved policies of its seed used, in both simulators, with the mobility reading from the training simulator.

**Primary contrasts.** All are in MuJoCo and average the two budgets within each seed. Averaging gives one answer per question with less noise.

| | Contrast | Seeds | Question |
|---|---|---|---|
| A1 | `unused` − `primitive` | 1000 to 1399 | Does searching alone leave a gap? |
| A2 | `reuse` with skills off − `unused` | 1000 to 1399 | Does training with skills add to it? |
| A3 | `discard` − `primitive` | 600 to 1399 | Does the lost practice leave a gap? |
| A4 | `unused` − `discard` | 600 to 1399 | Do the stored search steps help or harm? |

A1 and A2 use only the seeds whose `unused` learners have not been trained yet, because their values on the other seeds are known. The results of `primitive` and `reuse` are known on all seeds, and those of `unused` on seeds 600 to 999. Each contrast gets a 95% interval and an interval adjusted for four (98.75%).

An effect is called *clear* when its adjusted interval excludes zero and *minor* when that interval lies within ±2.5 points.

| Result | Reading |
|---|---|
| A1 clear and negative, A2 minor and not clearly negative | The gap comes from searching |
| A1 clear and negative, A2 clear and negative | Searching and training with skills both contribute |
| A1 not clear, A2 clear and negative | The gap comes from training with skills |
| Anything else | Unresolved |

| Result | Reading |
|---|---|
| A3 clear and negative, A4 minor and not clearly negative | Lost practice accounts for the cost of searching |
| A3 clear and negative, A4 clear and negative | Lost practice and the stored steps both contribute |
| A3 not clear, A4 clear and negative | The stored search steps account for the cost of searching |
| Anything else | Unresolved |

**Secondary, unadjusted.** The four contrasts for each budget, in the training simulator and, for A1 and A2, over all 800 seeds. The change in each contrast from the training simulator to MuJoCo, which shows whether the gap is specific to MuJoCo.

## Part B. The reverse test

Part B returns to the setting of the five-arm study: 10,800 steps, one update per five decisions, tests in the training simulator on 50 warehouse maps per seed. It uses new training seeds 1400 to 1799.

| Learner | Practice | Updates |
|---|---|---|
| `primitive` | All steps | One per five decisions |
| `shadow` | Steps left after search, search steps discarded | One per five decisions |
| `fewer` | All steps, as `primitive` | As many as `shadow` of the same seed made in each stage, spread evenly over the stage |

| | Primary contrast | Question |
|---|---|---|
| B1 | `fewer` − `primitive` | Do lost updates alone cause a loss? |
| B2 | `shadow` − `fewer` | Does lost practice cost more when updates are equal? |

The adjusted level is 97.5%. If B1 is clear and negative, lost updates alone cause a loss. The share B1 ÷ (`shadow` − `primitive`) is reported with an unadjusted 95% interval if `shadow` clearly trails `primitive` at the 95% level.

## Checks

- Before the main run, `primitive` and `unused` are retrained for seeds 600 and 866 at both budgets, and `primitive` and `shadow` of the five-arm study for seeds 200 and 279. Their training records and tests must match the saved ones exactly, or the study stops.
- Every record is checked for its seed, maps, step budget and update count. No tested policy may run a skill.

## Analysis

The training seed is the unit of analysis, and learners are paired by seed. Intervals are percentile intervals from 20,000 bootstrap samples of whole seeds (NumPy seed 7294).

On the saved seeds the paired differences, averaged over budgets, had standard deviations of 16 points for A1 and 12 for A2. This gives 80% power for differences of about 2.7 points in A1 with 400 seeds and 1.9 in A3 with 800, if A3 varies like A1. In the five-arm study the standard deviation was 25 points, which gives about 3.9 points for part B.

All seeds are retained. There is no interim analysis or early stopping of the study. An interrupted run may resume. A job that fails for a technical reason, such as lack of memory, is repeated with the same code, and `failures.log` lists every such case. Development seeds 96 and 97 are excluded. The paper will report the results whatever they show, and earlier results will stay as they were.

## Run

```powershell
.venv/Scripts/python.exe -m embodied.gap results/gap-dev --development
.venv/Scripts/python.exe -m embodied.gap results/gap --workers 6
.venv/Scripts/python.exe -m embodied.gap results/gap --report-only
```
