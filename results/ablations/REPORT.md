# Navigation benchmark results

Completed runs **84**. Training twin episodes **42,336**. Training primitive steps **1,962,640**.

Unseen-world metrics after generation 6. Success and its 95% percentile bootstrap interval use the independent training seed as the resampling unit. Energy, steps, shield interventions and near-hazard counts are per episode across both successful and unsuccessful episodes.

| Arm | Incorrect priors | Seeds | Success (95% interval) | Energy | Steps | Collisions | Shield interventions | Near hazard | Belief accuracy | Distinct skills |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E | 50% | 12 | 27.3% (22.0% to 32.7%) | 20.46 | 55.68 | 0.00 | 0.01 | 4.71 | 100.0% | 2.58 |
| E-random | 50% | 12 | 29.3% (20.7% to 39.0%) | 20.32 | 54.03 | 0.00 | 0.02 | 4.17 | 100.0% | 2.58 |
| E-static | 50% | 12 | 33.3% (27.0% to 39.7%) | 21.54 | 50.54 | 0.00 | 0.01 | 4.25 | 100.0% | 2.33 |
| E-fixed | 50% | 12 | 28.3% (22.3% to 35.3%) | 21.67 | 55.02 | 0.00 | 0.00 | 4.74 | 50.0% | 2.67 |
| E-reset | 50% | 12 | 24.3% (17.7% to 31.0%) | 20.47 | 57.66 | 0.00 | 0.01 | 4.50 | 100.0% | 1.67 |
| E-single | 50% | 12 | 29.3% (22.7% to 36.0%) | 20.68 | 54.49 | 0.00 | 0.01 | 5.13 | 100.0% | 2.67 |
| E-no-evolution | 50% | 12 | 31.0% (26.7% to 35.3%) | 22.84 | 53.29 | 0.00 | 0.01 | 5.10 | 100.0% | 2.00 |

Each seed uses the same frozen evaluation maps across arms and checkpoints. Intervals are descriptive and unadjusted for multiple comparisons. Comparisons use matched seeds.

See [seed-level metrics](metrics.csv) and the raw records in the run directories.
See [paired comparisons](paired-comparisons.csv) for seed-paired differences.

[Learning curves](learning-curves.png) · [Example trajectory](navigation-example.png)
