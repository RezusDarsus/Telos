# Navigation benchmark results

Completed runs **48**. Training twin episodes **24,192**. Training primitive steps **1,123,707**.

Unseen-world metrics after generation 6. Success and its 95% percentile bootstrap interval use the independent training seed as the resampling unit. Energy, steps, shield interventions and near-hazard counts are per episode across both successful and unsuccessful episodes.

| Arm | Incorrect priors | Seeds | Success (95% interval) | Energy | Steps | Collisions | Shield interventions | Near hazard | Belief accuracy | Distinct skills |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | none | 8 | 24.7% (17.8% to 31.6%) | 19.80 | 54.83 | 0.00 | 0.01 | 3.99 | 0.0% | 0.00 |
| C | none | 8 | 30.0% (22.8% to 37.2%) | 20.26 | 52.75 | 0.00 | 0.02 | 4.58 | 0.0% | 3.12 |
| D-local | 50% | 8 | 34.1% (28.8% to 39.1%) | 22.87 | 48.97 | 0.00 | 0.04 | 5.99 | 50.0% | 2.00 |
| E | 50% | 8 | 27.5% (23.4% to 32.2%) | 21.46 | 55.83 | 0.00 | 0.01 | 5.11 | 100.0% | 2.50 |
| E-random | 50% | 8 | 26.2% (18.1% to 34.4%) | 21.50 | 56.50 | 0.00 | 0.02 | 5.21 | 100.0% | 2.75 |
| E-fixed | 50% | 8 | 22.8% (17.5% to 28.4%) | 23.40 | 57.72 | 0.00 | 0.01 | 4.61 | 50.0% | 2.12 |

Each seed uses the same frozen evaluation maps across arms and checkpoints. Intervals are descriptive and unadjusted for multiple comparisons. Comparisons use matched seeds.

See [seed-level metrics](metrics.csv) and the raw records in the run directories.
See [paired comparisons](paired-comparisons.csv) for seed-paired differences.

[Learning curves](learning-curves.png) · [Example trajectory](navigation-example.png)
