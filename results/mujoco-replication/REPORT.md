# Held-out MuJoCo validation

The fast simulator and MuJoCo ran each controller in closed loop on the same held-out scenario seeds. MuJoCo integrates wheel joint dynamics and contact. The ranging and high-level battery interfaces are shared.

| Policy | Engine | Success | Contacts per episode | Goal distance |
|---|---|---:|---:|---:|
| reactive | fast | 70% | 1.30 | 2.73 |
| reactive | mujoco | 70% | 1.70 | 2.33 |
| lifelong_s20 | fast | 80% | 1.20 | 1.68 |
| lifelong_s20 | mujoco | 70% | 3.80 | 1.96 |
| lifelong_s21 | fast | 40% | 4.00 | 3.58 |
| lifelong_s21 | mujoco | 40% | 7.10 | 3.68 |
| lifelong_s22 | fast | 70% | 2.60 | 2.11 |
| lifelong_s22 | mujoco | 60% | 2.80 | 2.21 |
| lifelong_s23 | fast | 30% | 4.40 | 4.57 |
| lifelong_s23 | mujoco | 70% | 1.50 | 2.47 |
| lifelong_s24 | fast | 60% | 4.60 | 3.12 |
| lifelong_s24 | mujoco | 50% | 4.40 | 3.62 |

Each policy and engine used two seeds in each of five families. Policy weights were frozen. The independent wheel acceleration and braking traces are in [results.json](results.json).

[3D preview](mujoco-preview.png)
