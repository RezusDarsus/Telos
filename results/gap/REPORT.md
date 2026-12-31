# Where does the remaining gap come from?

All tests use single commands only, on 50 warehouse maps per seed. Differences are in percentage points of success. Simulation only.

## Part A. Primary contrasts, MuJoCo, mean of both budgets

| Contrast | Seeds | Difference | 95% interval | Adjusted 98.75% |
|---|---:|---:|---:|---:|
| A1: unused − primitive | 400 | -4.8 | -6.4 to -3.1 | -6.9 to -2.7 |
| A2: reuse − unused | 400 | +1.1 | -0.1 to +2.3 | -0.5 to +2.6 |
| A3: discard − primitive | 800 | -5.4 | -6.5 to -4.2 | -6.8 to -3.9 |
| A4: unused − discard | 800 | +1.0 | -0.1 to +2.2 | -0.5 to +2.5 |

- A1 and A2: **Unresolved**.
- A3 and A4: **Unresolved**.

## Part A. Secondary contrasts, unadjusted

| Contrast | Seeds | Difference | 95% interval |
|---|---:|---:|---:|
| A1, fast, mean | 400 | -3.3 | -4.8 to -1.8 |
| A1, fast, mean | 800 | -3.0 | -4.1 to -2.0 |
| A1, fast, 1x | 400 | -3.4 | -5.7 to -1.0 |
| A1, fast, 1x | 800 | -3.6 | -5.3 to -2.0 |
| A1, fast, 3x | 400 | -3.2 | -5.1 to -1.3 |
| A1, fast, 3x | 800 | -2.5 | -3.7 to -1.2 |
| A1, mujoco, mean | 800 | -4.3 | -5.5 to -3.2 |
| A1, mujoco, 1x | 400 | -4.7 | -7.3 to -2.2 |
| A1, mujoco, 1x | 800 | -4.7 | -6.5 to -2.9 |
| A1, mujoco, 3x | 400 | -4.8 | -6.8 to -2.8 |
| A1, mujoco, 3x | 800 | -3.9 | -5.3 to -2.6 |
| A1, MuJoCo minus training simulator | 800 | -1.3 | -2.1 to -0.5 |
| A2, fast, mean | 400 | +0.1 | -1.0 to +1.2 |
| A2, fast, mean | 800 | +0.2 | -0.6 to +1.0 |
| A2, fast, 1x | 400 | +0.4 | -1.2 to +2.1 |
| A2, fast, 1x | 800 | +0.5 | -0.7 to +1.6 |
| A2, fast, 3x | 400 | -0.2 | -1.7 to +1.3 |
| A2, fast, 3x | 800 | -0.0 | -1.1 to +1.0 |
| A2, mujoco, mean | 800 | +0.7 | -0.2 to +1.5 |
| A2, mujoco, 1x | 400 | +1.8 | +0.0 to +3.6 |
| A2, mujoco, 1x | 800 | +1.2 | -0.2 to +2.5 |
| A2, mujoco, 3x | 400 | +0.3 | -1.3 to +1.9 |
| A2, mujoco, 3x | 800 | +0.2 | -0.9 to +1.2 |
| A2, MuJoCo minus training simulator | 800 | +0.5 | -0.2 to +1.2 |
| A3, fast, mean | 800 | -4.3 | -5.4 to -3.3 |
| A3, fast, 1x | 800 | -7.4 | -9.1 to -5.7 |
| A3, fast, 3x | 800 | -1.3 | -2.5 to -0.0 |
| A3, mujoco, 1x | 800 | -8.5 | -10.3 to -6.6 |
| A3, mujoco, 3x | 800 | -2.3 | -3.6 to -0.9 |
| A3, MuJoCo minus training simulator | 800 | -1.0 | -1.9 to -0.2 |
| A4, fast, mean | 800 | +1.3 | +0.2 to +2.3 |
| A4, fast, 1x | 800 | +3.8 | +2.1 to +5.5 |
| A4, fast, 3x | 800 | -1.2 | -2.5 to +0.1 |
| A4, mujoco, 1x | 800 | +3.7 | +1.8 to +5.6 |
| A4, mujoco, 3x | 800 | -1.7 | -3.1 to -0.2 |
| A4, MuJoCo minus training simulator | 800 | -0.3 | -1.1 to +0.6 |

## Success rates over all 800 seeds

| Learner | Steps | Training simulator | MuJoCo |
|---|---|---:|---:|
| primitive | 1× | 43.8% | 53.8% |
| primitive | 3× | 52.1% | 67.0% |
| reuse, skills off | 1× | 40.6% | 50.3% |
| reuse, skills off | 3× | 49.6% | 63.2% |
| unused | 1× | 40.2% | 49.1% |
| unused | 3× | 49.6% | 63.1% |
| discard | 1× | 36.4% | 45.4% |
| discard | 3× | 50.8% | 64.7% |

## Part B. The reverse test

400 new training seeds, training simulator.

| Learner | Success | Mean updates |
|---|---:|---:|
| primitive | 39.6% | 2,133 |
| shadow | 27.7% | 1,444 |
| fewer | 28.3% | 1,444 |

| Contrast | Seeds | Difference | 95% interval | Adjusted 97.5% |
|---|---:|---:|---:|---:|
| B1: fewer − primitive | 400 | -11.3 | -13.4 to -9.1 | -13.7 to -8.8 |
| B2: shadow − fewer | 400 | -0.6 | -2.8 to +1.7 | -3.1 to +2.0 |
| shadow − primitive (unadjusted) | 400 | -11.8 | -14.0 to -9.6 | — |

Lost updates alone reproduced 95% of the search-only loss (95% interval 78% to 116%).

Intervals resample whole training seeds 20,000 times. Unresolved is not evidence of no effect.

[Protocol](../../GAP.md) · [Seeds, part A](seeds.csv) · [Seeds, part B](reverse.csv) · [Contrasts](contrasts.json) · [Manifest](manifest.json)
