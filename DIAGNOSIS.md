# Why did skills fail in MuJoCo? · diagnosis protocol

Written after the [final study](FINAL.md), the [MuJoCo comparison](CROSSCHECK.md), the skills-off follow-up and the [retest](RETEST.md) were read, and before any policy was run under a condition below on the main seeds. Simulation only. Nothing is retrained.

## What was known when this was written

- In MuJoCo, discovery trailed primitive learning by 6.7 points at 10,800 steps and 5.9 at 32,400. Correcting the mobility reading did not close the gap.
- An unplanned look at the saved records split the shift between simulators. Running skills accounted for −4.7 of −5.4 points at 10,800 steps and −4.3 of −5.7 at 32,400. Most of discovery's extra failures in MuJoCo were crashes.
- The best learner crashed about as often as the hand-written controller in MuJoCo (23.7% against 22.5%) but ran out of time more often (5.4% against 0%).
- On calibration maps outside every study, three forward commands moved the robot 0.30 m in the training simulator and 0.65 m in MuJoCo. Turning on the spot was similar (0.70 and 0.66 radians after three commands).

These observations suggested the three tests. Development seed 96 was used to check that the code runs. Its outcomes were not examined.

## Frozen policies and maps

The 400 training seeds (600 to 999) of the final study, at both step budgets: primitive learners, discovery learners, and the same discovery learners with skills off. Policies receive the mobility reading measured in the training simulator, as in the MuJoCo comparison. Warehouse tests reuse that comparison's 50 maps per seed, so every attempt is paired with a saved original.

**Reproduction check.** A new episode loop is needed to end skills early. Before the main run it repeats the original warehouse condition for 20 seeds (600, 620, ..., 980) in both simulators. Every saved field must match exactly, or the study stops.

## Test 1: robot speed

**Hypothesis.** A fixed sequence was selected on a robot that gains speed slowly. On a faster robot it travels too far and hits obstacles.

| Condition | Simulator | Change |
|---|---|---|
| `slowed` | MuJoCo | Forward and reverse commands follow the training simulator's top speed and rate of speed change |
| `quickened` | Training simulator | Forward and reverse motion follow MuJoCo's top speed, with a matching rate of speed change |

Everything else keeps the simulator's own rules, including turning, contact and friction. One gain per condition (1.19 and 3.46 m/s²) was set on 100 calibration maps so that the mean mobility reading matches the other simulator: 1.55 against 1.55, and about 3.37 against 3.38. No policy was involved.

**Primary quantities (8, adjusted to 99.375%).** The skill effect, which is skills on minus off in the same policies, and its change from the original condition, for two conditions and two budgets.

| Slowed MuJoCo | Condition |
|---|---|
| Accounts for the loss | The change is resolved and positive, and the skill effect is not resolved below zero |
| Accounts for part of the loss | The change is resolved and positive, and the skill effect is still resolved below zero |
| No support | Any other result |

| Quickened training simulator | Condition |
|---|---|
| Produces the loss | The change is resolved and negative, and the skill effect is resolved below zero |
| Reduces the benefit of skills | The change is resolved and negative, and the skill effect is not resolved below zero |
| No support | Any other result |

**Overall.** Speed is called the main cause of the skill loss only if slowing MuJoCo accounts for the loss at both budgets and quickening the training simulator has a resolved negative change at both budgets. If slowing accounts for all or part of the loss at any budget, but that standard is not met, speed contributes. Otherwise the explanation is not supported.

## Test 2: skills that can stop early

A skill ends after any command that leaves the front range reading below 0.24 of sensor range (1.25 m in the warehouse) or leaves no reading. The policy then chooses again. The threshold is the one the hand-written controller already used and was not tuned.

**Primary quantities (4, adjusted to 98.75%), in MuJoCo.** Stoppable skills minus full skills, and stoppable skills minus no skills, at two budgets. Stopping repairs the loss if the first is resolved and positive and the second is not resolved below zero. It repairs part of the loss if the first is resolved and positive and the second is still resolved below zero. Any other result gives no support. Skills are called useful in MuJoCo only if the second is resolved above zero.

**Secondary.** The same rule in the training simulator, and a rule that ends every skill after one command, which separates the choice of moment from simply shortening skills.

## Test 3: five other environments

Policies are tested in the hospital, forest, ice, disaster and low-gravity environments, on 20 new maps per environment and seed, in both simulators. These environments were part of training, so this widens the test beyond one return task without measuring success in unseen environments. Skills blocked at the end of training stay blocked, as in the warehouse test.

**Primary quantities (4, adjusted to 98.75%).** Discovery minus primitive learning, averaged equally over the five environments, for two simulators and two budgets.

**Secondary.** The skill effect averaged the same way, and both quantities in each environment. The hand-written controller is included for reference.

## Analysis

The training seed is the unit of analysis. Intervals are percentile intervals from 20,000 bootstrap samples of whole seeds (NumPy seed 7294), as before. Each test has its own adjustment for its number of primary quantities. "Resolved" means that the adjusted interval excludes zero, and "small" that it lies within ±5 points. Secondary results carry unadjusted 95% intervals. Counts of crashes, timeouts, early stops and contacts during skills are descriptive.

The paper will report all three tests whatever they show, as later studies on the same policies. The original results will stay as they were. There is no interim analysis or early stopping of the study. An interrupted run may resume. Development seed 96 is excluded.

## Run

```powershell
.venv/Scripts/python.exe -m embodied.diagnosis results/diagnosis-dev --development
.venv/Scripts/python.exe -m embodied.diagnosis results/diagnosis --workers 6
.venv/Scripts/python.exe -m embodied.diagnosis results/diagnosis --report-only
```
