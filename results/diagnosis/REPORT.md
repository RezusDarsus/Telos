# Why did skills fail in MuJoCo?

Frozen policies of the [final study](../final/REPORT.md) from 400 training seeds. Three tests designed after the [MuJoCo comparison](../crosscheck/REPORT.md) and the [retest](../retest/REPORT.md). Differences are in percentage points of success. Simulation only.

## 1. Robot speed

The skill effect is the same discovery policies with skills on minus off.

| Steps | Simulator | Original (95%) | Changed speed (95%) | Adjusted 99.375% | Change (95%) | Adjusted 99.375% | Reading |
|---|---|---:|---:|---:|---:|---:|---|
| 1× | MuJoCo, slowed | -2.5 (-3.6 to -1.3) | -1.1 (-2.2 to +0.1) | -2.7 to +0.5 | +1.4 (+0.3 to +2.4) | -0.1 to +2.9 | No support (any contribution is at most small) |
| 3× | MuJoCo, slowed | -2.9 (-3.9 to -1.9) | -1.4 (-2.3 to -0.4) | -2.7 to -0.1 | +1.5 (+0.5 to +2.5) | +0.2 to +2.8 | Accounts for part of the loss |
| 1× | Training simulator, quickened | +2.2 (+1.2 to +3.3) | +0.6 (-0.4 to +1.6) | -0.8 to +1.9 | -1.6 (-2.6 to -0.8) | -2.9 to -0.4 | Reduces the benefit of skills |
| 3× | Training simulator, quickened | +1.4 (+0.5 to +2.3) | +0.9 (+0.1 to +1.8) | -0.3 to +2.2 | -0.4 (-1.3 to +0.4) | -1.7 to +0.8 | No support (any contribution is at most small) |

Overall reading: **Speed contributes to the skill loss.**

Secondary, unadjusted 95% intervals.

| Steps | Condition | Discovery − primitive, original | Discovery − primitive, changed speed | Primitive success | Discovery success | Skills-off success |
|---|---|---:|---:|---:|---:|---:|
| 1× | slowed | -6.7 (-9.3 to -4.0) | -5.6 (-8.2 to -3.0) | 45.9% | 40.3% | 41.4% |
| 3× | slowed | -5.9 (-7.9 to -4.0) | -4.6 (-6.6 to -2.7) | 59.5% | 54.9% | 56.2% |
| 1× | quickened | -1.2 (-3.6 to +1.1) | -2.8 (-5.2 to -0.3) | 50.5% | 47.7% | 47.1% |
| 3× | quickened | -0.2 (-2.0 to +1.6) | -0.7 (-2.6 to +1.2) | 59.3% | 58.6% | 57.7% |

## 2. Skills that can stop early

Skills end when the front range reading falls below the hand-written controller's threshold.

| Steps | Stoppable − full skills, MuJoCo (95%) | Adjusted 98.75% | Stoppable − no skills, MuJoCo (95%) | Adjusted 98.75% | Reading |
|---|---:|---:|---:|---:|---|
| 1× | +1.3 (+0.9 to +1.8) | +0.8 to +1.9 | -1.1 (-2.2 to -0.1) | -2.5 to +0.2 | Repairs the loss |
| 3× | +1.1 (+0.7 to +1.5) | +0.6 to +1.6 | -1.8 (-2.7 to -0.8) | -3.0 to -0.6 | Repairs part of the loss |

Secondary, unadjusted 95% intervals.

| Steps | Rule | Simulator | Minus full skills | Minus no skills | Minus primitive | Skills ended early |
|---|---|---|---:|---:|---:|---:|
| 1× | front | fast | -0.5 (-0.9 to -0.1) | +1.7 (+0.6 to +2.7) | -1.8 (-4.1 to +0.6) | 18% |
| 3× | front | fast | -0.4 (-0.8 to -0.1) | +0.9 (+0.1 to +1.8) | -0.7 (-2.4 to +1.1) | 13% |
| 1× | front | mujoco | +1.3 (+0.9 to +1.8) | -1.1 (-2.2 to -0.1) | -5.3 (-8.0 to -2.7) | 19% |
| 3× | front | mujoco | +1.1 (+0.7 to +1.5) | -1.8 (-2.7 to -0.8) | -4.8 (-6.8 to -2.9) | 14% |
| 1× | every | fast | -0.7 (-1.5 to +0.1) | +1.5 (+0.7 to +2.4) | -1.9 (-4.3 to +0.4) | 99% |
| 3× | every | fast | -1.1 (-1.8 to -0.4) | +0.3 (-0.5 to +1.0) | -1.3 (-3.1 to +0.4) | 99% |
| 1× | every | mujoco | +2.4 (+1.6 to +3.2) | -0.1 (-1.1 to +0.9) | -4.3 (-6.8 to -1.7) | 99% |
| 3× | every | mujoco | +2.2 (+1.5 to +3.0) | -0.6 (-1.4 to +0.2) | -3.7 (-5.6 to -1.8) | 99% |

## 3. Five other environments

20 new maps per seed in each environment. The mean weights the five equally.

| Steps | Simulator | Discovery − primitive (95%) | Adjusted 98.75% | Verdict | Skills on − off (95%) |
|---|---|---:|---:|---|---:|
| 1× | fast | +0.5 (-1.5 to +2.6) | -2.0 to +3.1 | Small | +0.9 (+0.0 to +1.9) |
| 3× | fast | -1.8 (-3.4 to -0.2) | -3.8 to +0.2 | Small | +0.2 (-0.6 to +1.0) |
| 1× | mujoco | -2.8 (-4.7 to -0.9) | -5.2 to -0.4 | Resolved | -0.1 (-1.0 to +0.7) |
| 3× | mujoco | -2.8 (-4.1 to -1.6) | -4.5 to -1.2 | Resolved and small | -1.3 (-2.0 to -0.7) |

Secondary, unadjusted 95% intervals.

| Environment | Simulator | Steps | Primitive | Discovery | Hand-written | Discovery − primitive | Skills on − off |
|---|---|---|---:|---:|---:|---:|---:|
| hospital | fast | 1× | 43.2% | 39.6% | 59.9% | -3.6 (-6.1 to -1.2) | +0.7 (-0.6 to +1.9) |
| hospital | fast | 3× | 54.3% | 52.5% | 59.9% | -1.8 (-3.9 to +0.4) | +0.1 (-1.1 to +1.2) |
| hospital | mujoco | 1× | 42.4% | 34.7% | 52.5% | -7.7 (-10.1 to -5.3) | -2.5 (-3.8 to -1.2) |
| hospital | mujoco | 3× | 55.6% | 50.9% | 52.5% | -4.7 (-6.9 to -2.6) | -3.8 (-5.0 to -2.6) |
| forest | fast | 1× | 68.5% | 68.2% | 90.8% | -0.3 (-2.9 to +2.4) | -1.7 (-3.0 to -0.4) |
| forest | fast | 3× | 82.4% | 78.9% | 90.8% | -3.5 (-5.5 to -1.4) | -2.1 (-3.3 to -1.0) |
| forest | mujoco | 1× | 78.1% | 78.1% | 94.4% | -0.0 (-2.5 to +2.5) | +0.4 (-0.9 to +1.8) |
| forest | mujoco | 3× | 89.5% | 88.1% | 94.4% | -1.5 (-3.1 to +0.1) | -1.2 (-2.1 to -0.4) |
| ice | fast | 1× | 68.9% | 74.5% | 100.0% | +5.6 (+1.2 to +9.9) | +4.3 (+2.0 to +6.6) |
| ice | fast | 3× | 86.6% | 86.3% | 100.0% | -0.2 (-3.5 to +3.1) | +1.4 (-0.3 to +3.3) |
| ice | mujoco | 1× | 83.2% | 81.9% | 99.7% | -1.2 (-4.8 to +2.3) | +1.8 (+0.0 to +3.6) |
| ice | mujoco | 3× | 94.5% | 94.1% | 99.7% | -0.3 (-2.4 to +1.6) | +0.5 (-0.5 to +1.6) |
| disaster | fast | 1× | 21.0% | 16.9% | 11.4% | -4.1 (-5.8 to -2.3) | -0.4 (-1.5 to +0.7) |
| disaster | fast | 3× | 26.5% | 21.7% | 11.4% | -4.8 (-6.5 to -3.0) | -1.0 (-1.9 to -0.0) |
| disaster | mujoco | 1× | 32.4% | 26.2% | 27.0% | -6.2 (-8.3 to -4.1) | -0.9 (-2.1 to +0.3) |
| disaster | mujoco | 3× | 42.9% | 35.7% | 27.0% | -7.2 (-9.3 to -5.1) | -2.7 (-3.8 to -1.6) |
| unknown_planet | fast | 1× | 52.1% | 57.1% | 99.7% | +5.1 (+1.3 to +8.8) | +1.9 (-0.2 to +4.0) |
| unknown_planet | fast | 3× | 64.3% | 65.5% | 99.7% | +1.2 (-2.1 to +4.5) | +2.7 (+0.8 to +4.7) |
| unknown_planet | mujoco | 1× | 74.1% | 75.1% | 99.1% | +1.0 (-2.0 to +4.0) | +0.5 (-1.3 to +2.3) |
| unknown_planet | mujoco | 3× | 83.1% | 82.7% | 99.1% | -0.4 (-2.9 to +2.0) | +0.5 (-1.0 to +2.0) |

Intervals resample whole training seeds 20,000 times. The original warehouse condition was rerun for 20 seeds and matched every saved field. Unresolved is not evidence of no effect.

[Protocol](../../DIAGNOSIS.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · [Manifest](manifest.json)
