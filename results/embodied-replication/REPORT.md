# Continuous robot lifelong-learning benchmark

**20 runs** · **5 independent seeds per regime** · **3,360 training navigation episodes**

The curriculum goes from warehouse through hospital, forest, ice and disaster to unknown planet. The warehouse return evaluates the original frozen worlds after unknown-planet training. The agents receive no additional warehouse updates for that evaluation.

| Regime | First warehouse | Warehouse return | Unknown planet before training | Unknown planet after training | Nine other families at final test |
|---|---:|---:|---:|---:|---:|
| lifelong | 14.0% | 38.0% | 70.0% | 68.0% | 42.9% |
| reset | 14.0% | 14.0% | 0.0% | 38.0% | 16.7% |
| primitive | 8.0% | 52.0% | 36.0% | 74.0% | 39.6% |
| frozen-prior | 14.0% | 38.0% | 60.0% | 64.0% | 45.6% |

Warehouse return seed-paired differences · lifelong minus reset +24.0 points (per-seed range -20.0 to +60.0) · lifelong minus primitive -14.0 points (per-seed range -40.0 to +20.0).

## Discovered options and prior correction

| Regime | Programs admitted | Programs with distinct primitives | Post-stage calls per episode | Warehouse-return calls per episode | Harmful option flags | Prior error before → after |
|---|---:|---:|---:|---:|---:|---:|
| lifelong | 10 | 5 | 4.61 | 4.28 | 6 | 1.10 → 0.15 |
| reset | 7 | 4 | 1.46 | 4.00 | 0 | 1.10 → 0.15 |
| primitive | 0 | 0 | 0.00 | 0.00 | 0 | 1.10 → 0.15 |
| frozen-prior | 9 | 3 | 3.12 | 3.62 | 0 | 1.10 → 1.10 |

Programs come from executed action segments or their mutated recombinations. Admission compares the candidate with the primitive policy on independent held-out initiation states. The proposed program, paired reward change and validation count are in the proposal log. Post-stage calls measure actual deployment and can be sparse even when a candidate is admitted.

The warehouse return comparison includes all shared representations and replay experience. The primitive-only continual control isolates the contribution of admitting options. With a small seed count, results are descriptive.

[Per-stage metrics](checkpoints.csv) · [Background families](family-evaluations.csv) · [Learning plot](lifetime-curves.png)
[Skill proposal and admission log](skill-proposals.csv)
