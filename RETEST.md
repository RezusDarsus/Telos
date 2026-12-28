# Did an outdated physics reading cause the MuJoCo loss? · retest protocol

Written after the [final study](FINAL.md), the [MuJoCo comparison](CROSSCHECK.md) and the skills-off follow-up were read, and before any policy was run with a corrected reading. Simulation only. The state before this study is preserved in the git tag `part-1-original`.

## Why

Each policy receives a mobility reading: the robot drives forward briefly and the measured acceleration becomes one of its 24 inputs. The MuJoCo comparison kept the reading taken in the training simulator. Its protocol said so, but the paper did not discuss it as a possible cause. MuJoCo's robot accelerates about twice as fast, so the reading was wrong there. This study asks how much of discovery's MuJoCo loss that error explains.

## What was known when this was written

- The MuJoCo outcomes with the original reading, on the same maps used here.
- The readings themselves for seeds 600 to 659. In the warehouse they averaged 1.57 in the training simulator and 3.38 in MuJoCo, where all 60 exceeded 2.0.
- The input is half the reading, capped at 1.0. A corrected warehouse reading therefore enters the network as 1.0, against about 0.78 before. Networks did see 1.0 in training, because about 14% of training stages had readings above 2.0.
- Two reasons to expect a limited effect: primitive learners received the same wrong reading, and a skill's trigger does not use it.

No policy outcome under a corrected reading had been seen.

## Design

All 2,400 frozen final policies are tested. Discovery policies run with skills on and off, which gives eight cells per training seed. Nothing is retrained. Maps are the 50 per seed already used in the MuJoCo comparison, so every episode is paired with its original.

| Condition | Engine | Reading given to the policy | Role |
|---|---|---|---|
| `original` | Both | Measured in the training simulator | Saved records, not rerun except for the check below |
| `corrected` | MuJoCo | Measured in MuJoCo, same procedure and start maps, normal cap | Primary |
| `uncapped` | MuJoCo | As `corrected`, with the cap removed | Secondary |
| `swapped` | Training simulator | The MuJoCo reading, normal cap | Secondary: do policies use this input at all? |

`uncapped` feeds networks values they never saw in training. A poor result there would not show that the cap is harmless. Only retraining could test that.

**Reproduction check.** Before the main run, the `original` condition is rerun in both engines for 20 seeds (600, 620, ..., 980) in all eight cells. Every saved field of every episode must match exactly, or the study stops.

## Analysis

The training seed is the unit of analysis. Intervals are percentile intervals from 20,000 bootstrap samples of whole seeds (NumPy seed 7294), as before. Two gaps are studied at each step budget, in percentage points of success in MuJoCo:

- **Discovery gap:** `reuse` with skills on, minus `primitive`.
- **Skill effect:** `reuse` with skills on, minus the same policies with skills off.

Each gap has two primary quantities: its value under the corrected reading, and its change (corrected minus original). That makes eight primary intervals, each Bonferroni-adjusted to 99.375%. "Resolved" and "small" keep their meaning from the final protocol: the adjusted interval excludes zero, or lies within ±5 points.

| Reading of a gap | Condition |
|---|---|
| The outdated reading accounts for the loss | The change is resolved and positive, and the corrected gap is not resolved below zero |
| It accounts for part of the loss | The change is resolved and positive, and the corrected gap is still resolved below zero |
| No support for this explanation | The change is not resolved, or is negative. If it is also small, any contribution is at most small |

Secondary results carry unadjusted 95% intervals: the effect of the correction on each cell's success, `reuse` minus `unused`, both gaps under `uncapped`, and the effect of `swapped` on each cell. The share of episodes whose outcome changed is descriptive.

The paper will report this study as a later addition whatever it shows, and the original MuJoCo results will stay as they were.

There is no interim analysis or early stopping. An interrupted run may resume. Development seed 96 is excluded.

## Run

```powershell
.venv/Scripts/python.exe -m embodied.retest results/retest-dev --development
.venv/Scripts/python.exe -m embodied.retest results/retest --workers 6
.venv/Scripts/python.exe -m embodied.retest results/retest --report-only
```
