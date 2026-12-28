# Do discovered skills help once training is fair?

400 fresh training seeds and 50 warehouse return maps per seed, at the update levels chosen in tuning. Arms at the same budget make the same number of updates. Simulation only.

| Steps | Controller | Goals / attempts | Success | Contacts | Skill calls | Updates | Skills admitted per learner |
|---|---|---:|---:|---:|---:|---:|---:|
| 1× | primitive | 8,725/20,000 | 43.6% | 7.19 | 0.00 | 4,266 | 0.00 |
| 1× | reuse | 8,453/20,000 | 42.3% | 7.42 | 3.34 | 4,266 | 1.42 |
| 1× | unused | 7,979/20,000 | 39.9% | 7.34 | 0.00 | 4,266 | 1.40 |
| 3× | primitive | 10,401/20,000 | 52.0% | 6.75 | 0.00 | 6,453 | 0.00 |
| 3× | reuse | 10,403/20,000 | 52.0% | 6.81 | 3.31 | 6,453 | 1.14 |
| 3× | unused | 10,137/20,000 | 50.7% | 6.85 | 0.00 | 6,453 | 1.15 |
| — | reactive | 11,709/20,000 | 58.5% | 7.00 | — | — | — |

## Primary contrasts

| Steps | Contrast | Difference (pp) | 95% interval | Adjusted 98.75% interval | Reading |
|---|---|---:|---:|---:|---|
| 1× | reuse − primitive | -1.4 | -3.8 to +1.0 | -4.4 to +1.6 | Small |
| 3× | reuse − primitive | +0.0 | -1.7 to +1.8 | -2.2 to +2.2 | Small |
| 1× | reuse − unused | +2.4 | +0.6 to +4.2 | +0.1 to +4.7 | Resolved and small |
| 3× | reuse − unused | +1.3 | -0.0 to +2.7 | -0.4 to +3.1 | Small |

## Secondary contrasts

Unadjusted intervals.

| Steps | Contrast | Difference (pp) | 95% interval |
|---|---|---:|---:|
| 1× | unused − primitive | -3.7 | -6.0 to -1.4 |
| 1× | reactive − primitive | +14.9 | +13.1 to +16.8 |
| 1× | reactive − reuse | +16.3 | +14.6 to +18.1 |
| 3× | unused − primitive | -1.3 | -3.0 to +0.3 |
| 3× | reactive − primitive | +6.5 | +5.2 to +7.8 |
| 3× | reactive − reuse | +6.5 | +5.1 to +8.0 |

Intervals resample whole training seeds 20,000 times. Resolved means the adjusted interval excludes zero. Small means it lies within ±5 points. Unresolved is not evidence of no effect.

[Protocol](../../FINAL.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · [Manifest](manifest.json)
