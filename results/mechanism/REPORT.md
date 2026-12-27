# Why does skill discovery lose? Five arms under one step budget

80 fresh training seeds, 10,800 simulator steps per learner and 50 warehouse return maps per seed. Simulation only.

| Controller | Goals / attempts | Success | Contacts | Skill calls | Updates | Search steps | Skills admitted |
|---|---:|---:|---:|---:|---:|---:|---:|
| primitive | 1,512/4,000 | 37.8% | 7.25 | 0.00 | 2,133 | 0 | 0 |
| discovery | 1,014/4,000 | 25.4% | 7.61 | 3.61 | 1,370 | 3,449 | 82 |
| reuse | 1,454/4,000 | 36.4% | 7.88 | 2.88 | 2,058 | 3,499 | 81 |
| updates | 1,442/4,000 | 36.0% | 7.53 | 3.35 | 2,133 | 3,519 | 92 |
| shadow | 1,033/4,000 | 25.8% | 7.71 | 0.00 | 1,436 | 3,485 | 82 |
| reactive | 2,352/4,000 | 58.8% | 6.97 | 0.00 | — | — | — |

## Primary contrasts

| Question | Contrast | Difference (pp) | 95% interval | Adjusted 98.33% interval | Resolved |
|---|---|---:|---:|---:|---|
| Cost of search | shadow − primitive | -12.0 | -17.4 to -6.5 | -18.5 to -5.3 | Yes |
| Value of reusing search experience | reuse − discovery | +11.0 | +6.2 to +15.7 | +5.1 to +16.7 | Yes |
| Value of matched updates | updates − discovery | +10.7 | +5.7 to +15.7 | +4.6 to +16.8 | Yes |

## Secondary contrasts

Unadjusted intervals.

| Question | Contrast | Difference (pp) | 95% interval |
|---|---|---:|---:|
| Replication of the matched study | discovery − primitive | -12.5 | -17.1 to -7.9 |
| Value of being able to execute skills | discovery − shadow | -0.5 | -4.7 to +3.7 |
| Reuse against primitive learning | reuse − primitive | -1.4 | -6.7 to +3.8 |
| Matched updates against primitive learning | updates − primitive | -1.7 | -6.8 to +3.3 |
| Skills enabled or masked, same discovery weights | discovery − discovery_masked | +3.2 | -0.1 to +6.7 |
| Skills enabled or masked, same reuse weights | reuse − reuse_masked | +1.7 | -0.2 to +3.6 |
| Skills enabled or masked, same updates weights | updates − updates_masked | +3.2 | +0.9 to +5.7 |
| Hand-written controller against primitive learning | reactive − primitive | +21.0 | +17.2 to +24.8 |

Intervals resample whole training seeds 20,000 times. An unresolved contrast is not evidence of no effect. 0 stages exhausted a search allowance. `reuse` changes both the replay data and the update count.

[Protocol](../../MECHANISM.md) · [Seed table](seeds.csv) · [Contrasts](contrasts.json) · [Manifest](manifest.json)
