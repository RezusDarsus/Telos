# Do discovered motion sequences help a robot return to a familiar warehouse?

*ZER navigation research · Working paper · Simulation only*

## Abstract

A mobile robot can retain a learned policy, store successful motion sequences, or do both. We asked how much the sequences contribute after the robot trains in five other environments. Across 46 fresh training pairs, each learner received 10,800 simulator steps, including the cost of discovering and testing sequences. The discovery agent reached the warehouse goal on 99 of 460 attempts (21.5%). The primitive-only learner succeeded on 173 (37.6%). The paired difference was −16.1 percentage points (95% bootstrap interval −23.9 to −8.3). Discovery left fewer opportunities for policy updates. In a separate test of five earlier policies, disabling sequences changed outcomes on 160 of 500 maps but shifted mean success by only 0.4 points. The evidence favors spending this limited budget on primitive learning, while the value of invoking individual sequences varies between policies.

## What counts as a skill?

The options framework describes actions that can occupy several time steps [1]. Our continuous agent can select a short sequence such as two forward movements, a right arc and two more forward movements. The agent checks whether the sequence is eligible before starting it. It then follows those commands without steering again until the sequence or episode ends. This makes a short routine cheap to invoke but limits its response to a crossing obstacle.

Durugkar and colleagues found that macro-actions could speed learning in Atari games [2]. Here, a different task tests whether a sequence remains useful after the controller learns elsewhere. Continual World emphasizes transfer to subsequent tasks [3]. We instead measure performance upon returning to an earlier task. This outcome combines retention with any gains from later training.

## How to read the comparisons

We average successes within each training seed, then compare learners using paired seeds. Two methods may share the same test maps yet visit different states. Following prior work on uncertainty in reinforcement learning [4], we report differences and show variation between runs. Extra maps improve the assessment of a fixed controller. Only additional training runs capture more variation in the learning process.

---

## Grid navigation with imperfect information

The grid experiment tests a different skill representation. A skill scores primitive movements using up to two phases of feature weights. A common action filter excludes moves that violate modeled occupancy constraints. The full agent evolves programs, probes terrain costs and adjusts priorities. We inverted half of the ten supplied terrain beliefs in the primary comparison. Ordinary reinforcement learning received no terrain beliefs.

![Figure 1. Final success on unseen maps. Differences use the full agent as the first term. Intervals resample paired training seeds.](figures/grid-comparison.png)

## The choice of baseline changes the conclusion

At the last checkpoint, the full agent reached 29.8% success. Its advantage over ordinary reinforcement learning was 8.9 percentage points (95% paired interval +5.3 to +12.6). The fixed library reached 39.7%. The full agent trailed it by 9.9 points (−13.7 to −6.1). Differences use the underlying counts before rounding.

Each arm had 1,620 training episodes per seed and 25 final unseen maps per seed. The arms spent these episodes differently. Within the full architecture, replacing evolutionary search with two fixed skills also freed episodes for learning. That variant reached 35.8%, so the comparison reflects both the skill set and the use of the training budget.

In a separate four-way comparison with the library held fixed, updating beliefs changed success by −1.0 points (−3.6 to +1.6). Adaptive priorities changed it by −5.9 points (−7.8 to −3.8). These effects average over the two settings of the other factor. The deterministic probes made terrain costs easy to identify. Recovering them did not guarantee better routes.

---

## Returning after five intervening tasks

The continuous simulator models traction, battery use and moving obstacles. The robot trains in a warehouse, hospital, forest, ice field, disaster area and low-gravity environment, in that order. In the initial replication each stage had 28 training episodes. We evaluated the final policy on the same ten held-out warehouse maps used at the first stage of each seed, without additional warehouse training. Success requires reaching the correct floor within 0.66 m of the goal.

![Figure 2. Warehouse return by training seed. Each observation summarizes ten maps. The five seed pairs provide the independent comparisons.](figures/warehouse-return.png)

## A control for retained experience

Both continual agents carry network weights, optimizer state and replay experience across tasks. The primitive learner uses seven commands. The other can also invoke sequences from earlier trajectories or recombinations of those sequences. A third learner resets at each transition, losing earlier experience and its mobility estimates.

The option learner beat the reset control by 24 percentage points on average. Against the primitive learner its differences were +20, −20, 0, −30 and −40 points for seeds 20 through 24. Its mean deficit of 14 points is sensitive to individual runs. An earlier three-seed pilot with 24 episodes per stage found the two continual learners tied at 70.8%.

The option learner admitted ten sequences across the five runs. In seed 20, a reverse, left arc and forward sequence lost 0.097 reward units on average across 12 validation starts in the disaster environment. The agent rejected it. Admission tests local reward and contact changes, while the outcome above measures completion of a whole route.

---

## Separating execution from training

Two interventions probe different mechanisms. Blocking learned sequences after training preserves the same action values for the primitive commands. Training a second learner with no sequences also changes its exploration history, the states in its replay buffer and the number of decisions that trigger learning updates.

## Frozen policies on fresh warehouse maps

For each of the original five training pairs we drew 100 fresh warehouse maps. The full controller, the same controller with its sequences masked and the independently trained primitive controller faced the same maps. We first reproduced the recorded success, contact, step and option-call counts for their 100 original unmasked reference episodes.

| Controller | Success | Contacts per episode | Calls per episode |
|---|---:|---:|---:|
| Sequences enabled | 50.0% | 6.92 | 4.67 |
| Same weights, masked | 49.6% | 6.93 | 0.00 |
| Trained on primitives | 52.8% | 7.02 | 0.00 |

Enabling sequences changed success by +0.4 percentage points (95% paired bootstrap interval −12.2 to +9.6). The differences ranged from −23 points to +14 across training seeds. Only the enabled controller succeeded on 81 maps and only the masked controller succeeded on 79. The small average hides changes of outcome on 32% of maps.

The enabled controller trailed the separately trained primitive controller by 2.8 points (−10.2 to +6.6). Both intervals enumerate all 3,125 ordered bootstrap samples of five paired training seeds. They describe a small set of policies. The results leave considerable uncertainty about how a new policy would behave.

## Matching the cost of discovery

Finding a sequence uses simulator interactions. The agent samples rewarding segments of two, three or five actions, recombines some of them and tests proposals against its primitive selector. Selection and validation use separate maps. For an admitted sequence, validation must include at least four eligible starts, a mean reward gain above 0.06, enough wins and no net increase in contacts.

Matching training episodes alone leaves this search cost uncontrolled. We therefore chose a practical target of one extra success per ten return attempts. With a paired standard deviation of 24.1 points in the initial five runs, a normal approximation suggested 46 pairs for 80% power at a two-sided 5% level. This planning estimate depends on a small sample from a different budget.

---

## Discovery under a fixed step budget

We trained 46 fresh pairs (seeds 100–145), matched by initialization and world streams. Both agents spent 1,800 simulator steps at each of six stages, including calibration. The discovery agent also paid for transfer screening, a midpoint search and both branches of each candidate test. The control used the remaining steps for primitive navigation. Evaluation used ten warehouse maps per pair, separate from training.

![Figure 3. Differences in warehouse return after training under equal interaction budgets. The interval resamples 46 whole pairs 20,000 times.](figures/matched-training.png)

The discovery agent won 11 pairs, tied seven and lost 28. Its mean deficit of 16.1 points is inconsistent with the targeted 10-point advantage under this protocol. The 95% interval also includes deficits smaller than ten points. Contact counts averaged 8.27 ticks per attempt with discovery and 7.33 with primitive learning.

## What changed during training?

Only 25 of 46 discovery agents invoked any sequence on return. Disabling sequences reduced successes from 99 to 89 in 460 attempts. The difference favoring access to sequences was +2.2 points (−1.5 to +6.1), leaving the direction of this secondary effect uncertain.

Discovery and transfer checks consumed 3,352 steps on average, about 31% of the budget. The agent admitted 37 programs across 276 rounds. Each sequence also generated just one decision for several commands. The discovery arm averaged 1,416 gradient updates against 2,133 in the control. This design estimates the combined effect of that allocation. It cannot isolate how much of the shortfall came from fewer updates.

---

## Transfer to wheel dynamics

The physics check compares closed-loop behavior in the training simulator and MuJoCo. In the latter, wheel joints and contacts determine chassis motion. The controllers still share approximate ranging and battery interfaces. The scripted controller follows the goal bearing and turns away from close obstacles. Contact counts refer to control ticks containing contact.

On the original ten MuJoCo scenarios, the five frozen option learners averaged 58% success. The scripted controller reached 70%. The five learned policies faced the same ten scenes. Repeating a scene with a different controller does not make it a new scene.

## A paired check on 25 new scenes

Five scenes in each of five environment families supplied a new test. Each engine ran the five policies per regime from the earlier 28-episode replication and one scripted controller, for 550 closed-loop runs in total. Both engines used the default mobility estimate of 0.75. This differs from the remembered calibration in the warehouse evaluation.

![Figure 4. Engine agreement by controller type. A disagreement means the same controller reached the goal in only one simulator on a paired scene.](figures/engine-agreement.png)

The option learners reached 68.8% success in MuJoCo and 50.4% in the fast simulator. On 33 of 125 paired trials only MuJoCo reached the goal and on ten only the fast simulator did. In MuJoCo the primitive learners reached 66.4%, putting the option learners ahead by 2.4 points on average. Differences ranged from −16 to +36 points across training seeds. The scripted controller led both groups with 22 successes in 25 MuJoCo scenes.

---

## Limits and interpretation

The curriculum order is fixed. The grid agent uses engineered state features and exact short-range occupancy. The continuous agent observes a simulator-provided goal bearing. Neither study establishes behavior on physical hardware. The grid and continuous experiments use different policies and training rules, so pooling their success rates would obscure the question each experiment asks.

The most informative comparison for the warehouse question is a learner that keeps experience while using only primitive commands. A reset control alone would attribute too much of the observed improvement to skill discovery. The original 28-episode schedule and the later 1,800-step schedule differ in both how maps are sampled and how candidate search is funded. The absolute rates are specific to each experiment.

## Protocol changes and next test

The first development run exhausted its discovery allowance before any sequence could qualify. Before the 46-pair run, we limited candidate scoring to four eligible starts, used two selection and two validation maps, and allowed up to 780 search steps and 420 transfer-screening steps per stage. A second development run confirmed that the learner could admit a sequence. Both development seeds stayed outside the main analysis.

A useful next test would give both agents the same number of optimizer updates while preserving the simulator-step budget. Comparing that result with the present estimate could help distinguish the cost of reduced training frequency from the value of the sequences themselves.

## Reproduction

The repository includes the [grid protocol](../PROTOCOL.md), [continuous training commands](../EMBODIED.md), [figure data](figures/README.md) and [original grid study](../PAPER.md). See the [frozen comparison](../results/followup/REPORT.md), [matched protocol](../MATCHED.md), [matched results](../results/matched-training/REPORT.md) and [transfer check](../results/transfer-validation/REPORT.md) for the underlying records. Run `python -m research.figures`, `python -m research.figures --matched` and `python -m research.build_paper` from the project root to regenerate the figures and PDF.

## References

[1] Sutton, R. S., Precup, D. & Singh, S. (1999). [Between MDPs and semi-MDPs](https://doi.org/10.1016/S0004-3702%2899%2900052-1). Artificial Intelligence, 112, 181–211.

[2] Durugkar, I. P., Rosenbaum, C., Dernbach, S. & Mahadevan, S. (2016). [Deep reinforcement learning with macro-actions](https://arxiv.org/abs/1606.04615). arXiv preprint.

[3] Wołczyk, M. et al. (2021). [Continual World](https://papers.nips.cc/paper/2021/hash/ef8446f35513a8d6aa2308357a268a7e-Abstract.html). NeurIPS 34.

[4] Agarwal, R. et al. (2021). [Deep reinforcement learning at the edge of the statistical precipice](https://proceedings.neurips.cc/paper/2021/hash/f514cec81cb148559cf475e7426eed5e-Abstract.html). NeurIPS 34.
