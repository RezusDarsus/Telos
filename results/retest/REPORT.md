# Did an outdated physics reading cause the MuJoCo loss?

All 2,400 frozen policies of the [final study](../final/REPORT.md), retested on the 50 maps per seed of the [MuJoCo comparison](../crosscheck/REPORT.md). That comparison gave policies the mobility reading measured in the training simulator. Simulation only.

The warehouse reading averaged 1.56 in the training simulator and 3.37 in MuJoCo. 100% of MuJoCo readings exceeded the 2.0 cap, against 0% in the training simulator.

## Primary results

| Steps | Gap in MuJoCo | Original reading (95%) | Corrected (95%) | Corrected, adjusted 99.375% | Change (95%) | Change, adjusted 99.375% | Reading |
|---|---|---:|---:|---:|---:|---:|---|
| 1× | discovery gap | -6.7 (-9.3 to -4.0) | -7.0 (-9.7 to -4.2) | -10.7 to -3.1 | -0.3 (-1.6 to +1.1) | -2.1 to +1.6 | No support (any contribution is at most small) |
| 3× | discovery gap | -5.9 (-7.9 to -4.0) | -5.5 (-7.4 to -3.6) | -8.2 to -2.8 | +0.4 (-0.7 to +1.6) | -1.2 to +2.0 | No support (any contribution is at most small) |
| 1× | skill effect | -2.5 (-3.6 to -1.3) | -1.8 (-2.9 to -0.6) | -3.3 to -0.2 | +0.7 (-0.2 to +1.7) | -0.6 to +2.1 | No support (any contribution is at most small) |
| 3× | skill effect | -2.9 (-3.9 to -1.9) | -2.8 (-3.8 to -1.8) | -4.1 to -1.4 | +0.1 (-0.7 to +0.9) | -1.1 to +1.2 | No support (any contribution is at most small) |

The discovery gap is `reuse` minus `primitive`. The skill effect is the same `reuse` policies with skills on minus off.

## What each reading did to each controller

Success, then the change from the original reading with an unadjusted 95% interval, then the share of episodes whose outcome changed.

| Controller | MuJoCo, original | Corrected | Uncapped | Training simulator, original | MuJoCo reading given in the training simulator |
|---|---:|---:|---:|---:|---:|
| primitive at 1x | 53.3% | 51.6%, -1.7 (-2.7 to -0.8), 28.4% | 38.9%, -14.4 (-16.3 to -12.4), 41.0% | 42.9% | 41.3%, -1.5 (-2.3 to -0.8), 24.0% |
| reuse at 1x | 46.6% | 44.6%, -2.0 (-2.9 to -1.1), 28.8% | 30.6%, -16.1 (-18.0 to -14.2), 40.0% | 41.6% | 38.4%, -3.2 (-4.1 to -2.3), 26.6% |
| unused at 1x | 48.6% | 45.6%, -3.0 (-4.0 to -2.1), 29.2% | 30.4%, -18.2 (-20.2 to -16.2), 40.7% | 38.9% | 36.7%, -2.3 (-3.2 to -1.4), 24.9% |
| primitive at 3x | 66.8% | 65.5%, -1.3 (-2.1 to -0.5), 25.8% | 56.9%, -9.9 (-11.6 to -8.2), 37.8% | 52.0% | 51.4%, -0.6 (-1.4 to +0.2), 21.7% |
| reuse at 3x | 60.9% | 60.1%, -0.8 (-1.6 to -0.0), 27.6% | 50.8%, -10.1 (-11.8 to -8.4), 40.5% | 51.8% | 50.5%, -1.3 (-2.1 to -0.6), 24.4% |
| unused at 3x | 63.8% | 62.1%, -1.6 (-2.5 to -0.8), 27.4% | 53.1%, -10.7 (-12.5 to -8.9), 39.2% | 50.3% | 49.2%, -1.1 (-1.9 to -0.3), 22.6% |
| reuse at 1x, skills off | 49.1% | 46.4%, -2.7 (-3.6 to -1.8), 30.1% | 28.8%, -20.4 (-22.4 to -18.2), 41.9% | 39.4% | 35.9%, -3.5 (-4.4 to -2.7), 25.5% |
| reuse at 3x, skills off | 63.8% | 62.8%, -0.9 (-1.8 to -0.1), 27.7% | 52.4%, -11.3 (-13.0 to -9.7), 39.4% | 50.4% | 49.4%, -1.0 (-1.8 to -0.2), 23.8% |

## Secondary gaps

Unadjusted 95% intervals.

| Steps | Gap | Original | Corrected | Uncapped |
|---|---|---:|---:|---:|
| 1× | discovery gap | -6.7 (-9.3 to -4.0) | -7.0 (-9.7 to -4.2) | -8.3 (-11.4 to -5.3) |
| 3× | discovery gap | -5.9 (-7.9 to -4.0) | -5.5 (-7.4 to -3.6) | -6.1 (-8.6 to -3.6) |
| 1× | skill effect | -2.5 (-3.6 to -1.3) | -1.8 (-2.9 to -0.6) | +1.8 (+0.6 to +3.0) |
| 3× | skill effect | -2.9 (-3.9 to -1.9) | -2.8 (-3.8 to -1.8) | -1.6 (-2.5 to -0.8) |
| 1× | reuse − unused | -1.9 (-4.0 to +0.1) | -1.0 (-2.9 to +1.0) | +0.2 (-2.0 to +2.3) |
| 3× | reuse − unused | -2.9 (-4.3 to -1.4) | -2.1 (-3.6 to -0.5) | -2.3 (-4.2 to -0.3) |

Uncapped inputs lie outside what the networks saw in training, so that column cannot show whether learners would benefit from an uncapped reading. Intervals resample whole training seeds 20,000 times. The original condition was rerun for 20 seeds and matched every saved field.

[Protocol](../../RETEST.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · [Manifest](manifest.json)
