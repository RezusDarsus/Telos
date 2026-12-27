# Navigation benchmark results

Completed runs **336**. Training twin episodes **544,320**. Training primitive steps **25,739,645**.

Unseen-world metrics after generation 6. Success and its 95% percentile bootstrap interval use the independent training seed as the resampling unit. Energy, steps, shield interventions and near-hazard counts are per episode across both successful and unsuccessful episodes.

| Arm | Incorrect priors | Seeds | Success (95% interval) | Energy | Steps | Collisions | Shield interventions | Near hazard | Belief accuracy | Distinct skills |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E | 50% | 48 | 29.8% (26.6% to 33.3%) | 22.27 | 54.59 | 0.00 | 0.01 | 4.54 | 100.0% | 2.29 |
| E-random | 50% | 48 | 30.2% (27.1% to 33.6%) | 22.02 | 53.73 | 0.00 | 0.02 | 4.72 | 100.0% | 2.23 |
| E-static | 50% | 48 | 30.8% (27.1% to 34.3%) | 22.57 | 52.44 | 0.00 | 0.03 | 5.05 | 100.0% | 1.98 |
| E-fixed | 50% | 48 | 29.0% (25.9% to 32.2%) | 22.47 | 54.63 | 0.00 | 0.01 | 4.92 | 50.0% | 2.12 |
| E-reset | 50% | 48 | 29.6% (26.4% to 33.1%) | 20.93 | 54.44 | 0.00 | 0.02 | 4.33 | 100.0% | 1.58 |
| E-single | 50% | 48 | 29.5% (26.5% to 32.8%) | 22.03 | 54.46 | 0.00 | 0.01 | 4.59 | 100.0% | 2.50 |
| E-no-evolution | 50% | 48 | 35.8% (32.8% to 38.8%) | 21.59 | 50.93 | 0.00 | 0.02 | 4.95 | 100.0% | 2.00 |

Each seed uses the same frozen evaluation maps across arms and checkpoints. Intervals are descriptive and unadjusted for multiple comparisons. Comparisons use matched seeds.

See [seed-level metrics](metrics.csv) and the raw records in the run directories.
See [paired comparisons](paired-comparisons.csv) for seed-paired differences.

[Learning curves](learning-curves.png) · [Example trajectory](navigation-example.png)
