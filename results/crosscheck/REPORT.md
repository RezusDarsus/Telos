# Does the final result survive different physics?

All 2,400 frozen policies from the [final study](../final/REPORT.md) and the hand-written controller, on 50 new warehouse maps per training seed in both simulators. MuJoCo is a second simulator, not a robot.

| Controller | Success, training simulator | Success, MuJoCo | Contacts, training simulator | Contacts, MuJoCo | Only training simulator reached goal | Only MuJoCo reached goal |
|---|---:|---:|---:|---:|---:|---:|
| reactive | 59.0% | 73.3% | 6.96 | 5.00 | 12.8% | 27.1% |
| primitive at 1× | 42.9% | 53.3% | 7.25 | 6.29 | 14.9% | 25.3% |
| reuse at 1× | 41.6% | 46.6% | 7.53 | 6.95 | 18.0% | 23.0% |
| unused at 1× | 38.9% | 48.6% | 7.50 | 6.55 | 14.4% | 24.1% |
| primitive at 3× | 52.0% | 66.8% | 6.69 | 5.12 | 13.1% | 28.0% |
| reuse at 3× | 51.8% | 60.9% | 6.81 | 5.71 | 16.4% | 25.5% |
| unused at 3× | 50.3% | 63.7% | 6.90 | 5.38 | 14.0% | 27.5% |

## Primary contrasts

| Steps | Contrast | Training simulator (95%) | MuJoCo (95%) | MuJoCo adjusted 98.75% | Training simulator reading | MuJoCo reading | Change (95%) | Carries over |
|---|---|---:|---:|---:|---|---|---:|---|
| 1× | reuse − primitive | -1.2 (-3.6 to +1.1) | -6.7 (-9.3 to -4.0) | -10.1 to -3.3 | Small | Resolved | -5.4 (-7.3 to -3.5) | No |
| 3× | reuse − primitive | -0.2 (-2.0 to +1.6) | -5.9 (-7.9 to -4.0) | -8.4 to -3.5 | Small | Resolved | -5.7 (-7.3 to -4.1) | No |
| 1× | reuse − unused | +2.7 (+0.9 to +4.4) | -1.9 (-4.0 to +0.1) | -4.5 to +0.6 | Resolved and small | Small | -4.6 (-6.2 to -3.0) | No |
| 3× | reuse − unused | +1.5 (+0.1 to +2.9) | -2.9 (-4.3 to -1.4) | -4.8 to -1.0 | Small | Resolved and small | -4.4 (-5.7 to -3.0) | No |

Differences are in percentage points. Intervals resample whole training seeds 20,000 times. The engines share maps, range sensing, the goal bearing and battery rules. Unresolved is not evidence of no effect.

[Protocol](../../CROSSCHECK.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · [Manifest](manifest.json)
