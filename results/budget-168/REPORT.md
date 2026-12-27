# Navigation benchmark results

Completed runs **48**. Training twin episodes **48,384**. Training primitive steps **2,264,463**.

Unseen-world metrics after generation 6. Success and its 95% percentile bootstrap interval use the independent training seed as the resampling unit. Energy, steps, shield interventions and near-hazard counts are per episode across both successful and unsuccessful episodes.

| Arm | Incorrect priors | Seeds | Success (95% interval) | Energy | Steps | Collisions | Shield interventions | Near hazard | Belief accuracy | Distinct skills |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | none | 8 | 19.7% (15.6% to 23.1%) | 18.31 | 58.34 | 0.00 | 0.01 | 4.58 | 0.0% | 0.00 |
| C | none | 8 | 26.9% (21.6% to 31.9%) | 20.16 | 53.33 | 0.00 | 0.03 | 6.04 | 0.0% | 3.12 |
| D-local | 50% | 8 | 39.4% (35.3% to 43.4%) | 23.43 | 47.25 | 0.00 | 0.03 | 6.77 | 50.0% | 2.00 |
| E | 50% | 8 | 25.6% (21.2% to 30.0%) | 23.17 | 56.92 | 0.00 | 0.01 | 5.04 | 100.0% | 2.00 |
| E-random | 50% | 8 | 25.6% (20.0% to 31.6%) | 22.53 | 56.16 | 0.00 | 0.01 | 4.93 | 100.0% | 2.62 |
| E-fixed | 50% | 8 | 20.6% (13.8% to 28.1%) | 23.74 | 58.50 | 0.00 | 0.01 | 4.42 | 50.0% | 2.38 |

Each seed uses the same frozen evaluation maps across arms and checkpoints. Intervals are descriptive and unadjusted for multiple comparisons. Comparisons use matched seeds.

See [seed-level metrics](metrics.csv) and the raw records in the run directories.
See [paired comparisons](paired-comparisons.csv) for seed-paired differences.

[Learning curves](learning-curves.png) · [Example trajectory](navigation-example.png)
