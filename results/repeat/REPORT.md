# Does the search find more than repeated forward motion?

400 new training seeds and 50 warehouse maps per seed, the same maps in both simulators. Differences are in percentage points of success. Simulation only.

| Controller | Steps | Training simulator | MuJoCo | Steps inside skills, MuJoCo |
|---|---|---:|---:|---:|
| primitive | 1× | 44.8% | 54.3% | 0% |
| primitive | 3× | 52.1% | 67.1% | 0% |
| reuse | 1× | 42.9% | 47.6% | 18% |
| reuse | 3× | 50.5% | 60.1% | 22% |
| given | 1× | 53.0% | 55.9% | 44% |
| given | 3× | 56.1% | 61.8% | 39% |
| reactive | — | 58.4% | 72.8% | — |

## Planned contrasts

| Contrast | Simulator | Steps | Difference | 95% interval | Adjusted 98.75% | Reading |
|---|---|---|---:|---:|---:|---|
| given − reuse | fast | 1× | +10.1 | +8.1 to +12.2 | +7.5 to +12.8 | Given repeats are worth more than discovery |
| given − reuse | fast | 3× | +5.6 | +3.7 to +7.6 | +3.2 to +8.1 | Given repeats are worth more than discovery |
| given − reuse | mujoco | 1× | +8.3 | +6.1 to +10.6 | +5.5 to +11.2 | Given repeats are worth more than discovery |
| given − reuse | mujoco | 3× | +1.7 | -0.5 to +3.9 | -1.1 to +4.5 | No more than a small difference |
| given − primitive | fast | 1× | +8.2 | +6.1 to +10.3 | +5.5 to +10.9 | Resolved |
| given − primitive | fast | 3× | +4.0 | +2.2 to +5.8 | +1.7 to +6.4 | Resolved |
| given − primitive | mujoco | 1× | +1.6 | -0.7 to +3.8 | -1.3 to +4.4 | Small |
| given − primitive | mujoco | 3× | -5.4 | -7.3 to -3.5 | -7.8 to -3.0 | Resolved |
| reuse − primitive | fast | 1× | -1.9 | -4.3 to +0.5 | -5.0 to +1.2 | Small. Repeated |
| reuse − primitive | fast | 3× | -1.6 | -3.5 to +0.2 | -4.0 to +0.7 | Small. Repeated |
| reuse − primitive | mujoco | 1× | -6.8 | -9.3 to -4.2 | -10.0 to -3.5 | Resolved. Repeated |
| reuse − primitive | mujoco | 3× | -7.0 | -9.2 to -5.0 | -9.7 to -4.3 | Resolved. Repeated |

## Skills on minus off, same policies

Secondary, unadjusted 95% intervals.

| Policies | Simulator | Steps | Difference |
|---|---|---|---:|
| reuse | fast | 1× | +1.0 (-0.0 to +2.0) |
| reuse | fast | 3× | +1.8 (+1.0 to +2.6) |
| reuse | mujoco | 1× | -3.9 (-5.0 to -2.8) |
| reuse | mujoco | 3× | -2.6 (-3.7 to -1.5) |
| given | fast | 1× | +10.8 (+9.4 to +12.3) |
| given | fast | 3× | +3.6 (+2.7 to +4.5) |
| given | mujoco | 1× | +3.7 (+1.9 to +5.4) |
| given | mujoco | 3× | -2.4 (-3.4 to -1.5) |

## What discovery found

| Steps | Skills accepted | Only forward | Most common |
|---|---:|---:|---|
| 1× | 539 | 58% | forward forward forward forward forward (216), forward forward forward (70), forward forward (18) |
| 3× | 486 | 74% | forward forward forward forward forward (203), forward forward forward (113), forward forward (25) |

Intervals resample whole training seeds 20,000 times. Unresolved is not evidence of no effect.

[Protocol](../../REPEAT.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · [Manifest](manifest.json)
