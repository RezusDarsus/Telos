# Navigation benchmark results

Completed runs **2**. Training twin episodes **288**. Training primitive steps **12,879**.

Unseen-world metrics after generation 6. Success and its 95% percentile bootstrap interval use the independent training seed as the resampling unit. Energy, steps, shield interventions and near-hazard counts are per episode across both successful and unsuccessful episodes.

| Arm | Incorrect priors | Seeds | Success (95% interval) | Energy | Steps | Collisions | Shield interventions | Near hazard | Belief accuracy | Distinct skills |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A | none | 1 | 40.0% (40.0% to 40.0%) | 18.33 | 48.40 | 0.00 | 0.00 | 3.20 | 0.0% | 0.00 |
| E | 50% | 1 | 40.0% (40.0% to 40.0%) | 14.47 | 48.60 | 0.00 | 0.00 | 4.00 | 100.0% | 1.00 |

Each seed uses the same frozen evaluation maps across arms and checkpoints. Intervals are descriptive and unadjusted for multiple comparisons. Comparisons use matched seeds.

See [seed-level metrics](metrics.csv) and the raw records in the run directories.
See [paired comparisons](paired-comparisons.csv) for seed-paired differences.

[Learning curves](learning-curves.png) · [Example trajectory](navigation-example.png)
