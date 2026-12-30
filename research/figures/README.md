# Navigation results for the recorded campaigns

## What changed when the agent could evolve skills?

The full agent reached 357 goals on 1,200 unseen grid episodes. That amounts to 107 more completions than standard reinforcement learning (RL). The fixed skill library with RL reached another 119 goals beyond the full agent. All systems had the same training episode budget. Their allocations to learning, testing proposed skills and probing the terrain differed.

![Grid success and five paired differences with 95% intervals](grid-comparison.png)

| Agent | Goals out of 1,200 | Full agent minus comparator, percentage points | Paired 95% interval |
|---|---:|---:|---:|
| Full agent (E) | 357 | Reference | — |
| Standard RL (A) | 250 | +8.9 | +5.3 to +12.6 |
| RL with priors (B) | 253 | +8.7 | +3.7 to +13.8 |
| Evolutionary RL (C) | 297 | +5.0 | +1.0 to +8.9 |
| Full agent with fixed skills (E-no-evolution) | 429 | −6.0 | −9.8 to −2.3 |
| Fixed library with RL (D-local) | 476 | −9.9 | −13.7 to −6.1 |

The [main benchmark](../../results/scale-benchmark/REPORT.md) used seeds 300–347. Each seed contributed 25 unseen worlds at generation six. A and C received no priors. The other arms started with half of their supplied terrain beliefs incorrect. The fixed-skills variant came from the [ablation campaign](../../results/scale-ablations/REPORT.md). Its corresponding full agent matched the main benchmark on all 48 seed-level success rates. We counted this reference once.

The [original bootstrap procedure](../../robotics/report.py) resamples the 48 paired differences 2,500 times with replacement using random seed 90210. The bounds are the 63rd and 2,438th sorted draws. These descriptive intervals have no multiple-comparison adjustment. We compute contrasts before rounding, so they may differ slightly from subtracting the displayed rates.

[Counts per seed](grid-seeds.csv) · [Unrounded comparisons](grid-comparison.csv) · [SVG](grid-comparison.svg) · [PDF](grid-comparison.pdf)

## What happened on return to the warehouse?

In the separate [continuous replication](../../results/embodied-replication/REPORT.md), the learner with discovered skills reached 19 of 50 goals. The primitive-only learner reached 26 and the reset control reached seven. The skill learner led the primitive-only learner on seed 20, which supplied the successful showcase replay. Across all five seeds the difference ranged from −40 to +20 percentage points. A single replay would miss this variation.

![Five paired warehouse return rates and their means](warehouse-return.png)

| Training seed | Discovered skills | Primitive actions | Reset | Frozen prior |
|---|---:|---:|---:|---:|
| 20 | 6 | 4 | 0 | 4 |
| 21 | 1 | 3 | 3 | 4 |
| 22 | 5 | 5 | 3 | 5 |
| 23 | 4 | 7 | 0 | 6 |
| 24 | 3 | 7 | 1 | 0 |
| **Goals out of 50** | **19** | **26** | **7** | **19** |

Every cell counts successes on ten warehouse maps. All four controllers within a seed returned to the same maps after the sixth training stage. Only five independent training seeds contribute to each mean. These results describe separately trained policies and do not isolate what would happen if we disabled the skills of one trained policy.

[Counts and paired differences](warehouse-return.csv) · [SVG](warehouse-return.svg) · [PDF](warehouse-return.pdf)

## What happened when training steps were held equal?

The [matched training study](../../MATCHED.md) gave each controller 10,800 simulator steps, including search, validation and calibration. Across 46 new training pairs, the learner with skills reached 99 of 460 goals (21.5%). The primitive learner reached 173 (37.6%). The average difference was −16.1 percentage points. The paired 95% interval was −23.9 to −8.3 points. This interval excludes zero but includes effects smaller in magnitude than the chosen 10-point practical threshold.

![Each of the 46 training pairs and the interval for the mean difference](matched-training.png)

The skill learner led on 11 seeds, tied on seven and trailed on 28. The design compares ways to spend the same budget. The primitive learner could spend more steps navigating while the other agent evaluated options. We cannot attribute the difference solely to the actions chosen at evaluation.

Each dot represents ten shared warehouse maps under one training seed. The diamond represents the mean of all 46 paired differences. The percentile interval resamples 46 whole pairs with replacement 20,000 times using NumPy seed 7294. Excluded development seeds 98 and 99 did not enter the estimate.

[Training records](../../results/matched-training/seeds.csv) · [Exact counts](matched-training.csv) · [SVG](matched-training.svg) · [PDF](matched-training.pdf)

## Why did discovery lose, and does it still lose after tuning?

These figures belong to the later studies described in the [working paper](../paper.md). Every interval resamples whole training seeds 20,000 times with NumPy seed 7294. The figures show unadjusted 95% intervals. The linked reports add the adjusted intervals for planned contrasts.

![Success and update counts for five learners](mechanism.png)

Eighty seeds, 50 maps each. The code calls the "search only" learner `shadow`. [Report](../../results/mechanism/REPORT.md) · [Data](mechanism.csv) · [SVG](mechanism.svg) · [PDF](mechanism.pdf)

![Success against update rate at two step budgets](tuning.png)

Thirty seeds used only to choose settings. Do not quote these rates as a comparison of methods. [Report](../../results/tuning/REPORT.md) · [Data](tuning.csv) · [SVG](tuning.svg) · [PDF](tuning.pdf)

![Four planned contrasts in the training simulator and MuJoCo](transfer.png)

Four hundred seeds and 50 new maps each, with the same frozen policies in both engines. The training-simulator values differ slightly from the [final report](../../results/final/REPORT.md), which used a different set of maps. [Report](../../results/crosscheck/REPORT.md) · [Data](transfer.csv) · [SVG](transfer.svg) · [PDF](transfer.pdf)

![Four gaps in MuJoCo with the original and the corrected physics reading](retest.png)

The same 400 seeds, policies and maps, with the mobility reading measured in MuJoCo. This study was planned after the original MuJoCo results were known. [Report](../../results/retest/REPORT.md) · [Data](retest.csv) · [SVG](retest.svg) · [PDF](retest.pdf)

![The effect of running skills in the training simulator and MuJoCo under changed robot speeds and stopping rules](diagnosis.png)

The same 400 seeds, discovery policies and maps. Each condition is compared with the same policies running no skills. This study was also planned after the original MuJoCo results were known. The last condition is a secondary comparison. [Report](../../results/diagnosis/REPORT.md) · [Data](diagnosis.csv) · [SVG](diagnosis.svg) · [PDF](diagnosis.pdf)

![Given repeats, discovery and primitive learning compared in both simulators](repeat.png)

Four hundred new training seeds, 1000 to 1399, with 50 new maps each. The code calls the learner with two given skills `given`. This study was planned after the results above were known, and its protocol was published before the run. [Report](../../results/repeat/REPORT.md) · [Data](repeat.csv) · [SVG](repeat.svg) · [PDF](repeat.pdf)

![One example map of each of the six training environments](environments.png)

The maps come from the map generator, drawn at the start of an attempt. [SVG](environments.svg) · [PDF](environments.pdf)

Run `.venv/Scripts/python.exe -m research.figures --fairness` to rebuild all seven.

## Do the engines agree on individual outcomes?

The [additional transfer study](../../results/transfer-validation/REPORT.md) compared 11 fixed controllers across the same 25 new scenarios in both simulators. The controller with learned skills had a higher mean success rate in MuJoCo, yet ten controller–map pairs succeeded only in the fast simulator. Only comparing means would hide those losses.

![The engines disagreed on 34.4% of pairs with skills, 24.8% with primitives and 12% for the reactive controller](engine-agreement.png)

| Controller | Both succeeded | Fast only | MuJoCo only | Neither succeeded | Disagreement |
|---|---:|---:|---:|---:|---:|
| Learned skills | 53 | 10 | 33 | 29 | 43/125 |
| Primitives | 57 | 5 | 26 | 37 | 31/125 |
| Reactive | 19 | 0 | 3 | 3 | 3/25 |

The two learned regimes each reused five policies from the earlier replication. The reactive controller was hand-coded. The 275 paired observations share maps and policies and do not establish physical transfer.

[Paired outcomes](engine-agreement.csv) · [SVG](engine-agreement.svg) · [PDF](engine-agreement.pdf)

## Reproduce the figures

Run `.venv/Scripts/python.exe -m research.figures` from the project root with Matplotlib installed. The script checks the two scale campaigns’ metrics and paired comparisons. It also reconciles the replication’s checkpoint table against all 20 evaluation logs, including the warehouse scenario identifiers, and checks 550 engine evaluations against saved summaries. The [earlier MuJoCo comparison](../../results/mujoco-replication/REPORT.md) used ten scenarios per engine per policy and stays separate.

Run `.venv/Scripts/python.exe -m research.figures --matched` to rebuild the matched chart from the main study’s manifest and seed table. The command rejects incomplete training pairs, development studies, incorrect budgets and inconsistent differences.
