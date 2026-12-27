# Navigation benchmark results

Completed runs **960**. Training twin episodes **1,555,200**. Training primitive steps **71,402,590**.

Unseen-world metrics after generation 6. Success and its 95% percentile bootstrap interval use the independent training seed as the resampling unit. Energy, steps, shield interventions and near-hazard counts are per episode across both successful and unsuccessful episodes.

| Arm | Incorrect priors | Seeds | Success (95% interval) | Energy | Steps | Collisions | Shield interventions | Near hazard | Belief accuracy | Distinct skills |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | none | 48 | 20.8% (18.7% to 23.0%) | 19.78 | 56.18 | 0.00 | 0.02 | 4.89 | 0.0% | 0.00 |
| B | none | 48 | 19.0% (16.2% to 21.9%) | 24.37 | 58.29 | 0.00 | 0.02 | 5.32 | 0.0% | 0.00 |
| B | 0% | 48 | 17.8% (15.0% to 20.6%) | 24.76 | 59.28 | 0.00 | 0.03 | 5.85 | 100.0% | 0.00 |
| B | 30% | 48 | 21.8% (18.4% to 25.2%) | 24.81 | 55.80 | 0.00 | 0.03 | 5.71 | 70.0% | 0.00 |
| B | 50% | 48 | 21.1% (18.2% to 24.1%) | 24.33 | 56.38 | 0.00 | 0.02 | 5.59 | 50.0% | 0.00 |
| B | 70% | 48 | 18.0% (15.4% to 20.8%) | 25.11 | 57.89 | 0.00 | 0.02 | 5.48 | 30.0% | 0.00 |
| B | 100% | 48 | 22.8% (20.1% to 25.5%) | 24.37 | 55.27 | 0.00 | 0.03 | 5.98 | 0.0% | 0.00 |
| C | none | 48 | 24.8% (21.8% to 27.6%) | 21.00 | 53.55 | 0.00 | 0.02 | 4.91 | 0.0% | 3.02 |
| D-local | none | 48 | 38.8% (35.5% to 42.1%) | 21.98 | 47.79 | 0.00 | 0.03 | 5.66 | 0.0% | 2.00 |
| D-local | 0% | 48 | 40.8% (38.0% to 43.5%) | 21.73 | 46.91 | 0.00 | 0.03 | 5.27 | 100.0% | 2.00 |
| D-local | 30% | 48 | 38.1% (35.0% to 41.2%) | 21.93 | 48.72 | 0.00 | 0.03 | 5.60 | 70.0% | 2.00 |
| D-local | 50% | 48 | 39.7% (36.2% to 43.1%) | 22.11 | 47.11 | 0.00 | 0.02 | 5.27 | 50.0% | 2.00 |
| D-local | 70% | 48 | 39.1% (36.2% to 41.8%) | 21.95 | 47.89 | 0.00 | 0.03 | 5.52 | 30.0% | 2.00 |
| D-local | 100% | 48 | 39.8% (37.2% to 42.4%) | 21.89 | 47.24 | 0.00 | 0.02 | 5.11 | 0.0% | 2.00 |
| E | none | 48 | 27.8% (24.7% to 31.0%) | 22.04 | 55.50 | 0.00 | 0.01 | 4.41 | 100.0% | 2.38 |
| E | 0% | 48 | 28.8% (25.6% to 32.6%) | 21.96 | 55.17 | 0.00 | 0.01 | 4.48 | 100.0% | 2.31 |
| E | 30% | 48 | 29.8% (26.2% to 33.4%) | 21.60 | 54.47 | 0.00 | 0.02 | 4.74 | 100.0% | 2.33 |
| E | 50% | 48 | 29.8% (26.6% to 33.3%) | 22.27 | 54.59 | 0.00 | 0.01 | 4.54 | 100.0% | 2.29 |
| E | 70% | 48 | 30.0% (27.3% to 32.7%) | 21.84 | 54.36 | 0.00 | 0.01 | 4.72 | 100.0% | 2.38 |
| E | 100% | 48 | 27.3% (24.1% to 30.9%) | 22.06 | 55.86 | 0.00 | 0.01 | 5.16 | 100.0% | 2.38 |

Each seed uses the same frozen evaluation maps across arms and checkpoints. Intervals are descriptive and unadjusted for multiple comparisons. Comparisons use matched seeds.

See [seed-level metrics](metrics.csv) and the raw records in the run directories.
See [paired comparisons](paired-comparisons.csv) for seed-paired differences.

[Learning curves](learning-curves.png) · [Example trajectory](navigation-example.png)
