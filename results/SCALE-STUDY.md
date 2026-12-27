# Two-million-episode simulation benchmark

The completed campaign ran **2,099,520 training simulator episodes** across **1,296 runs** with **48 independent training seeds per condition**. After excluding 48 duplicate full-agent reference runs shared by the main and ablation matrices, the count is **2,021,760 training episodes**. Each run used six generations of 270 training episodes and 450 evaluation episodes. This campaign used the same navigation simulator and policies as the smaller studies. The audit reconciled 97,142,235 training primitive steps and 583,200 evaluation episodes and verified one saved trajectory per run. The shared simulator shield yielded zero recorded collisions under the modeled occupancy rules.

## Held-out navigation at 50% prior corruption

Each reported arm was evaluated on 1,200 final unseen episodes, 25 per independent training seed. A and C use no supplied terrain beliefs by design. Intervals on differences are paired over the 48 seeds and use the seed as the resampling unit.

| Agent | Final unseen success | Full agent minus comparator (95% interval) |
|---|---:|---:|
| Standard RL | 20.8% | +8.9 pp (+5.3 to +12.6) |
| RL with supplied priors | 21.1% | +8.7 pp (+3.7 to +13.8) |
| Evolutionary RL | 24.8% | +5.0 pp (+1.0 to +8.9) |
| Fixed skill library and RL | 39.7% | −9.9 pp (−13.7 to −6.1) |
| Full local agent | 29.8% | — |
| Full architecture with fixed skills and no evolutionary search | 35.8% | −6.0 pp (−9.8 to −2.3) |

The full agent outperformed standard RL in this campaign. The fixed skill library with RL scored highest among these six agents. A higher episode budget and a fresh seed cohort distinguish this campaign from the earlier benchmark. Their individual effects cannot be isolated from this comparison. The separate [matched-budget study](BUDGET-STUDY.md) compares two shorter budgets on the same seeds.

## Belief correction and ablations

All **288** full-agent runs in the main matrix recovered all ten terrain signs by generation 5, across all six prior conditions. At 50% corruption, the full policy finished 0.75 points ahead of the fixed-belief ablation. The interval spans −2.4 to +3.8 points. Under this simulator intervention, belief correction is reproducible, and its isolated effect on navigation success is uncertain.

The fixed-skill variant that retained the correction mechanism outperformed the evolutionary variant by 6.0 points. Replacing candidate rollout episodes with additional RL training also changed how it spent its budget. The other ablations had paired final unseen success intervals that included zero.

## Artifacts

- [Main campaign report](scale-benchmark/REPORT.md) · [Metrics](scale-benchmark/metrics.csv) · [Reconciliation audit](scale-benchmark/audit.json)
- [Ablation campaign report](scale-ablations/REPORT.md) · [Metrics](scale-ablations/metrics.csv) · [Reconciliation audit](scale-ablations/audit.json)
- [Robot Skill Lab preview](studio-preview.png) · [Run and replay instructions](../README.md)

All 48 repeated full-agent reference runs matched byte-for-byte on episode logs, saved policies, memory and showcase traces.
