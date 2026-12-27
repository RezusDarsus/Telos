# Navigation benchmark results

Completed runs **768**. Training twin episodes **1,244,160**. Training primitive steps **52,606,921**.

Unseen-world metrics after generation 6. Success and its 95% percentile bootstrap interval use the independent training seed as the resampling unit. Energy, steps, shield interventions and near-hazard counts are per episode across both successful and unsuccessful episodes.

| Arm | Incorrect priors | Seeds | Success (95% interval) | Energy | Steps | Collisions | Shield interventions | Near hazard | Belief accuracy | Distinct skills |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Library-static-fixed | none | 48 | 39.4% (36.3% to 42.4%) | 22.08 | 47.49 | 0.00 | 0.02 | 5.66 | 0.0% | 2.00 |
| Library-static-fixed | 0% | 48 | 41.2% (38.3% to 44.0%) | 21.84 | 47.17 | 0.00 | 0.02 | 5.51 | 100.0% | 2.00 |
| Library-static-fixed | 50% | 48 | 41.2% (38.3% to 43.9%) | 22.32 | 45.98 | 0.00 | 0.02 | 5.44 | 50.0% | 2.00 |
| Library-static-fixed | 100% | 48 | 41.2% (37.9% to 44.3%) | 22.27 | 46.75 | 0.00 | 0.03 | 5.61 | 0.0% | 2.00 |
| Library-static-updated | none | 48 | 40.8% (38.0% to 43.6%) | 21.87 | 47.09 | 0.00 | 0.03 | 5.54 | 100.0% | 2.00 |
| Library-static-updated | 0% | 48 | 41.6% (38.6% to 44.8%) | 21.60 | 46.66 | 0.00 | 0.03 | 5.41 | 100.0% | 2.00 |
| Library-static-updated | 50% | 48 | 41.8% (39.2% to 44.2%) | 21.79 | 46.54 | 0.00 | 0.03 | 5.52 | 100.0% | 1.98 |
| Library-static-updated | 100% | 48 | 39.9% (37.4% to 42.6%) | 22.25 | 47.65 | 0.00 | 0.03 | 5.66 | 100.0% | 2.00 |
| Library-adaptive-fixed | none | 48 | 37.8% (35.2% to 40.3%) | 22.32 | 49.78 | 0.00 | 0.02 | 4.87 | 0.0% | 2.00 |
| Library-adaptive-fixed | 0% | 48 | 37.0% (34.2% to 39.5%) | 22.11 | 50.34 | 0.00 | 0.03 | 5.02 | 100.0% | 2.00 |
| Library-adaptive-fixed | 50% | 48 | 36.8% (33.8% to 39.9%) | 22.72 | 50.16 | 0.00 | 0.02 | 5.62 | 50.0% | 2.00 |
| Library-adaptive-fixed | 100% | 48 | 36.3% (33.5% to 39.2%) | 22.59 | 49.97 | 0.00 | 0.02 | 5.16 | 0.0% | 2.00 |
| Library-adaptive-updated | none | 48 | 37.6% (34.9% to 40.4%) | 21.84 | 50.25 | 0.00 | 0.02 | 5.22 | 100.0% | 2.00 |
| Library-adaptive-updated | 0% | 48 | 36.4% (33.5% to 39.3%) | 21.71 | 50.91 | 0.00 | 0.02 | 5.17 | 100.0% | 2.00 |
| Library-adaptive-updated | 50% | 48 | 34.3% (31.4% to 37.2%) | 22.03 | 51.90 | 0.00 | 0.02 | 5.15 | 100.0% | 2.00 |
| Library-adaptive-updated | 100% | 48 | 36.8% (33.9% to 39.6%) | 22.03 | 50.86 | 0.00 | 0.02 | 5.38 | 100.0% | 2.00 |

Each seed uses the same frozen evaluation maps across arms and checkpoints. Intervals are descriptive and unadjusted for multiple comparisons. Comparisons use matched seeds.

See [seed-level metrics](metrics.csv) and the raw records in the run directories.
See [paired comparisons](paired-comparisons.csv) for seed-paired differences.

## Matched effects at 50% prior corruption

Final unseen success. Effects and intervals are in percentage points. Each main effect averages over both levels of the other factor. The interaction is the correction effect under adaptive weights minus the correction effect under static weights.

| Effect | Difference | 95% interval | Paired seeds |
|---|---:|---:|---:|
| Update beliefs from probes | -1.0 | -3.6 to +1.6 | 48 |
| Adapt priorities | -5.9 | -7.8 to -3.8 | 48 |
| Belief update × adaptive priorities | -3.1 | -7.4 to +1.2 | 48 |

[Factor effects by corruption level and task context](factorial-effects.csv)

[Learning curves](learning-curves.png) · [Example trajectory](navigation-example.png)
