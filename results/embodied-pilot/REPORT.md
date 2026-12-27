# Continuous robot lifelong-learning benchmark

**12 runs** · **3 independent seeds per regime** · **1,728 training navigation episodes**

The curriculum goes from warehouse through hospital, forest, ice and disaster to unknown planet. The warehouse return evaluates the original frozen worlds after unknown-planet training. The agents receive no additional warehouse updates for that evaluation.

| Regime | First warehouse | Warehouse return | Unknown planet before training | Unknown planet after training | Nine other families at final test |
|---|---:|---:|---:|---:|---:|
| lifelong | 8.3% | 70.8% | 83.3% | 91.7% | 39.8% |
| reset | 8.3% | 8.3% | 0.0% | 16.7% | 15.7% |
| primitive | 4.2% | 70.8% | 62.5% | 62.5% | 46.8% |
| frozen-prior | 20.8% | 70.8% | 83.3% | 37.5% | 39.4% |

Warehouse return seed-paired differences · lifelong minus reset +62.5 points (per-seed range +62.5 to +62.5) · lifelong minus primitive +0.0 points (per-seed range -12.5 to +12.5).

## Discovered options and prior correction

| Regime | Programs admitted | Programs with distinct primitives | Post-stage calls per episode | Warehouse-return calls per episode | Harmful option flags | Prior error before → after |
|---|---:|---:|---:|---:|---:|---:|
| lifelong | 4 | 1 | 3.15 | 4.50 | 3 | 1.04 → 0.13 |
| reset | 6 | 2 | 0.53 | 0.00 | 0 | 1.04 → 0.13 |
| primitive | 0 | 0 | 0.00 | 0.00 | 0 | 1.04 → 0.13 |
| frozen-prior | 3 | 2 | 1.99 | 5.50 | 2 | 1.04 → 1.04 |

Programs come from executed action segments or their mutated recombinations. Admission compares the candidate with the primitive policy on independent held-out initiation states. The proposed program, paired reward change and validation count are in the proposal log. Post-stage calls measure actual deployment and can be sparse even when a candidate is admitted.

The warehouse return comparison includes all shared representations and replay experience. The primitive-only continual control isolates the contribution of admitting options. With a small seed count, results are descriptive.

[Per-stage metrics](checkpoints.csv) · [Background families](family-evaluations.csv) · [Learning plot](lifetime-curves.png)
[Skill proposal and admission log](skill-proposals.csv)
