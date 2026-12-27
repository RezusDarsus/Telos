# Training-budget sensitivity

A fresh simulation study compared 84 and 168 training episodes per generation, over six generations. Both budgets used the same eight seeds (200–207), six arms and 40 held-out worlds per split and checkpoint. Terrain-prior arms used 50% corruption. The study ran 96 agents for 72,576 total training episodes.

| Arm | 84 episodes/gen | 168 episodes/gen | Paired change (95% interval) |
|---|---:|---:|---:|
| A | 24.7% | 19.7% | -5.0 pp (-9.7 to -0.9) |
| C | 30.0% | 26.9% | -3.1 pp (-9.1 to +3.1) |
| D-local | 34.1% | 39.4% | +5.3 pp (-2.2 to +13.7) |
| E | 27.5% | 25.6% | -1.9 pp (-4.1 to +0.9) |
| E-fixed | 22.8% | 20.6% | -2.2 pp (-8.4 to +3.4) |
| E-random | 26.2% | 25.6% | -0.6 pp (-6.6 to +5.0) |

The full agent corrected all ten terrain signs at both budgets. It finished 1.9 points lower with the larger budget, and its paired interval includes zero. The fixed skill library had the highest final unseen success at both budgets.

The larger budget adds RL episodes and spreads the within-generation exploration schedule over more steps. These comparisons use seed-paired intervals and describe the selected simulator and budgets.

[84-episode benchmark](budget-84/REPORT.md) · [168-episode benchmark](budget-168/REPORT.md)
