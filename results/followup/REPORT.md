# Frozen warehouse return

Each training pair faced 100 new maps shared across all three controllers. The five training pairs are the independent units. All 100 original reference episodes matched saved success, contacts, steps and option-call counts before analysis.

| Training seed | Enabled | Masked | Primitive | Enabled minus masked (pp) | Enabled minus primitive (pp) |
|---|---:|---:|---:|---:|---:|
| 20 | 71% | 68% | 56% | +3.0 | +15.0 |
| 21 | 20% | 43% | 27% | -23.0 | -7.0 |
| 22 | 58% | 44% | 70% | +14.0 | -12.0 |
| 23 | 49% | 49% | 49% | +0.0 | +0.0 |
| 24 | 52% | 44% | 62% | +8.0 | -10.0 |

## Paired success differences

**Enabled minus masked** averaged +0.4 percentage points (descriptive 95% paired bootstrap interval -12.2 to +9.6). On 81 maps only the enabled controller succeeded. On 79 only the comparator succeeded.

**Enabled minus primitive** averaged -2.8 percentage points (descriptive 95% paired bootstrap interval -10.2 to +6.6). On 83 maps only the enabled controller succeeded. On 97 only the comparator succeeded.

| Controller | Success | Contacts per episode | Option calls per episode |
|---|---:|---:|---:|
| Enabled | 50.0% | 6.92 | 4.67 |
| Masked | 49.6% | 6.93 | 0.00 |
| Primitive | 52.8% | 7.02 | 0.00 |

Enabled and masked share the same frozen lifelong weights. Primitive uses a separate continual learner trained without options. The primary mask contrast measures reliance at deployment. Training effects remain confounded by different interaction budgets in the original runs.

Intervals enumerate all 3,125 ordered bootstrap samples of five seed pairs. With only five pairs the estimates remain uncertain. Additional maps cannot replace independent training seeds.

[Protocol](../../FOLLOWUP.md) · [Episodes](episodes.csv) · [Seed pairs](seeds.csv) · [Manifest](manifest.json)
