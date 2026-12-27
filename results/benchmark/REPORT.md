# Navigation benchmark results

Completed runs **240**. Training twin episodes **120,960**. Training primitive steps **5,570,497**.

Unseen-world metrics after generation 6. Success and its 95% percentile bootstrap interval use the independent training seed as the resampling unit. Energy, steps, shield interventions and near-hazard counts are per episode across both successful and unsuccessful episodes.

| Arm | Incorrect priors | Seeds | Success (95% interval) | Energy | Steps | Collisions | Shield interventions | Near hazard | Belief accuracy | Distinct skills |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | none | 12 | 27.3% (23.3% to 31.7%) | 18.81 | 52.99 | 0.00 | 0.02 | 4.13 | 0.0% | 0.00 |
| B | none | 12 | 21.3% (12.7% to 30.7%) | 23.06 | 57.72 | 0.00 | 0.01 | 4.87 | 0.0% | 0.00 |
| B | 0% | 12 | 24.0% (17.7% to 32.0%) | 23.57 | 55.50 | 0.00 | 0.03 | 5.31 | 100.0% | 0.00 |
| B | 30% | 12 | 21.0% (14.7% to 28.7%) | 23.71 | 56.98 | 0.00 | 0.01 | 5.19 | 70.0% | 0.00 |
| B | 50% | 12 | 18.3% (13.7% to 23.0%) | 23.13 | 58.31 | 0.00 | 0.02 | 5.10 | 50.0% | 0.00 |
| B | 70% | 12 | 14.0% (8.7% to 20.0%) | 25.19 | 60.00 | 0.00 | 0.02 | 6.21 | 30.0% | 0.00 |
| B | 100% | 12 | 19.7% (14.0% to 25.7%) | 24.00 | 57.10 | 0.00 | 0.03 | 5.30 | 0.0% | 0.00 |
| C | none | 12 | 35.7% (28.7% to 43.7%) | 19.98 | 48.83 | 0.00 | 0.01 | 4.43 | 0.0% | 2.83 |
| D-local | none | 12 | 42.7% (36.0% to 49.0%) | 21.90 | 43.98 | 0.00 | 0.03 | 4.74 | 0.0% | 2.00 |
| D-local | 0% | 12 | 35.3% (30.0% to 40.3%) | 21.73 | 49.10 | 0.00 | 0.03 | 4.71 | 100.0% | 2.00 |
| D-local | 30% | 12 | 35.3% (29.3% to 41.7%) | 21.30 | 49.04 | 0.00 | 0.02 | 4.87 | 70.0% | 2.00 |
| D-local | 50% | 12 | 39.7% (34.7% to 45.0%) | 20.54 | 47.46 | 0.00 | 0.03 | 5.23 | 50.0% | 2.00 |
| D-local | 70% | 12 | 37.0% (32.0% to 41.3%) | 20.75 | 48.50 | 0.00 | 0.02 | 4.92 | 30.0% | 2.00 |
| D-local | 100% | 12 | 40.0% (35.3% to 45.0%) | 22.40 | 47.25 | 0.00 | 0.01 | 4.62 | 0.0% | 2.00 |
| E | none | 12 | 24.3% (18.3% to 30.7%) | 21.34 | 57.91 | 0.00 | 0.00 | 4.70 | 100.0% | 2.58 |
| E | 0% | 12 | 24.3% (18.0% to 31.7%) | 21.38 | 57.70 | 0.00 | 0.00 | 5.08 | 100.0% | 2.75 |
| E | 30% | 12 | 26.0% (19.3% to 33.0%) | 21.30 | 57.00 | 0.00 | 0.01 | 4.11 | 100.0% | 2.58 |
| E | 50% | 12 | 27.3% (22.0% to 32.7%) | 20.46 | 55.68 | 0.00 | 0.01 | 4.71 | 100.0% | 2.58 |
| E | 70% | 12 | 25.7% (18.0% to 33.7%) | 20.69 | 56.86 | 0.00 | 0.01 | 3.70 | 100.0% | 3.00 |
| E | 100% | 12 | 26.3% (20.0% to 33.0%) | 21.75 | 56.59 | 0.00 | 0.01 | 4.24 | 100.0% | 2.17 |

Each seed uses the same frozen evaluation maps across arms and checkpoints. Intervals are descriptive and unadjusted for multiple comparisons. Comparisons use matched seeds.

See [seed-level metrics](metrics.csv) and the raw records in the run directories.
See [paired comparisons](paired-comparisons.csv) for seed-paired differences.

[Learning curves](learning-curves.png) · [Example trajectory](navigation-example.png)
