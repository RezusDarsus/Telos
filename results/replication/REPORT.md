# Navigation benchmark results

Completed runs **60**. Training twin episodes **30,240**. Training primitive steps **1,421,549**.

Unseen-world metrics after generation 6. Success and its 95% percentile bootstrap interval use the independent training seed as the resampling unit. Energy, steps, shield interventions and near-hazard counts are per episode across both successful and unsuccessful episodes.

| Arm | Incorrect priors | Seeds | Success (95% interval) | Energy | Steps | Collisions | Shield interventions | Near hazard | Belief accuracy | Distinct skills |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | none | 12 | 27.7% (22.3% to 33.7%) | 19.12 | 53.33 | 0.00 | 0.02 | 5.05 | 0.0% | 0.00 |
| B | 50% | 12 | 20.7% (13.7% to 28.7%) | 23.89 | 57.26 | 0.00 | 0.02 | 5.34 | 50.0% | 0.00 |
| C | none | 12 | 29.0% (21.7% to 36.7%) | 21.79 | 51.08 | 0.00 | 0.04 | 5.74 | 0.0% | 2.83 |
| D-local | 50% | 12 | 42.0% (33.0% to 51.3%) | 21.46 | 45.28 | 0.00 | 0.03 | 5.98 | 50.0% | 2.00 |
| E | 50% | 12 | 25.3% (19.3% to 32.0%) | 20.56 | 56.12 | 0.00 | 0.02 | 5.16 | 100.0% | 2.75 |

Each seed uses the same frozen evaluation maps across arms and checkpoints. Intervals are descriptive and unadjusted for multiple comparisons. Comparisons use matched seeds.

See [seed-level metrics](metrics.csv) and the raw records in the run directories.
See [paired comparisons](paired-comparisons.csv) for seed-paired differences.

[Learning curves](learning-curves.png) · [Example trajectory](navigation-example.png)
