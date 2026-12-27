# Held-out MuJoCo validation

The fast simulator and MuJoCo ran each controller in closed loop on the same held-out scenario seeds. MuJoCo integrates wheel joint dynamics and contact. The ranging and high-level battery interfaces are shared.

| Policy | Engine | Success | Contacts per episode | Goal distance |
|---|---|---:|---:|---:|
| reactive | fast | 70% | 1.30 | 2.73 |
| reactive | mujoco | 70% | 1.70 | 2.33 |
| lifelong_s00 | fast | 50% | 4.70 | 2.52 |
| lifelong_s00 | mujoco | 40% | 4.80 | 2.76 |
| lifelong_s01 | fast | 60% | 3.30 | 2.98 |
| lifelong_s01 | mujoco | 70% | 3.10 | 2.44 |
| lifelong_s02 | fast | 60% | 2.80 | 3.08 |
| lifelong_s02 | mujoco | 70% | 2.80 | 2.37 |

Each policy and engine used two seeds in each of five families. Policy weights were frozen. The independent wheel acceleration and braking traces are in [results.json](results.json).

[3D preview](mujoco-preview.png)
