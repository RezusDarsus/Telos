# Self-Correcting Evolutionary Skill Learning in Autonomous Robotic Agents Under Imperfect Prior Knowledge

This is the original grid study. The [comparative working paper](research/paper.md) and [typeset PDF](research/paper.pdf) extend the analysis to continuous navigation and MuJoCo.

**Scope** · Simulation-only study and working paper

## Abstract

We study whether a mobile robot can build reusable skills from movement primitives, test faulty terrain beliefs and adapt its objectives in changing environments. A seeded navigation simulator combines an immutable action shield, semi-Markov Q-learning, evolutionary skill composition and matched terrain probes. The benchmark, ablations and fresh-seed replication comprise 384 completed runs, including 12 repeated reference runs, and 193,536 training simulator episodes. The complete local agent corrected every deliberately inverted terrain belief by generation 5. At 50% corruption it achieved 27.3% unseen-world success, equal to ordinary Q-learning, compared with 35.7% for evolutionary RL without supplied terrain beliefs and 39.7% for a heuristic skill library with RL. A follow-up campaign with 48 seeds per condition and 2,099,520 training episodes found 29.8% unseen success for the full local agent, 20.8% for ordinary Q-learning and 39.7% for the fixed skill library. In a separate matched fixed-library experiment, adaptive weights reduced unseen success by 5.9 percentage points on average, while the estimated navigation effect of belief updates remained uncertain. These results support bounded belief correction and show that successful correction can coexist with limited navigation transfer.

## 1. Introduction

Prior knowledge can guide exploration but can also bias an agent toward unsuitable actions. We investigate that tradeoff at two levels. The agent can revise evidence-backed terrain cost beliefs, and it can evolve temporally extended programs for choosing primitive actions. The action shield enforces separate constraints on each primitive. The study tests whether combining these mechanisms improves navigation after a shift in layout while tracking where the mechanisms help independently.

## 2. Related work and contribution

Sutton, Precup and Singh formalized temporal abstraction through options. Deep Skill Graphs and DIAYN show that agents can discover reusable behaviors or skill structures in simulated tasks. Our programs use bounded feature-weight phases and a small candidate validation protocol. [Options](https://www.cs.utexas.edu/~shivaram/readings/b2hd-SuttonPS1999.html) · [Deep Skill Graphs](https://proceedings.mlr.press/v139/bagaria21a) · [DIAYN](https://arxiv.org/abs/1802.06070)

Khadka and Tumer combine evolutionary search with off-policy gradient learning. Our implementation evolves skill programs and learns their invocation through semi-Markov tabular updates. Residual Policy Learning and Bayesian controller fusion are relevant precedents for using imperfect control priors, while our ten terrain propositions explicitly expose which supplied beliefs were preserved or corrected. [Evolution-guided RL](https://arxiv.org/abs/1805.07917) · [Residual Policy Learning](https://arxiv.org/abs/1812.06298) · [Bayesian controller fusion](https://journals.sagepub.com/doi/full/10.1177/02783649231167210)

Active Domain Randomization and unsupervised environment design select or generate informative simulator conditions. Our interventions select the terrain identity in a controlled one-step pair. Prior work on shielding and continual robotic learning informs the separation of action constraints, retention and transfer metrics. [Active Domain Randomization](https://proceedings.mlr.press/v100/mehta20a.html) · [Unsupervised Environment Design](https://arxiv.org/abs/2012.02096) · [Shielded RL](https://arxiv.org/abs/1708.08611) · [Continual World](https://arxiv.org/abs/2105.10919)

The contribution is a reproducible benchmark that measures belief corruption and recovery alongside skill admission, usage and transfer under a common simulator-episode budget. The related-work review is preliminary, and publication novelty remains unverified.

## 3. Methods

### Agent and simulator

The action space consists of forward, backward, turn left, turn right and stop. The simulator provides map boundaries, static occupancy, moving obstacle schedules, battery and terrain-specific motion costs. All arms use the same shield. An option executes up to two feature-scoring phases, each of bounded duration. After an option of duration `k`, Q-learning observes the discounted primitive reward accumulated over that option and applies the continuation discount `γ^k`. The cost terms reflect elapsed time, energy and proximity, with additions for progress, novelty and task completion. The full specification is in the [study protocol](PROTOCOL.md).

In each evolutionary generation, paired simulator trials rank proposals, and new validation maps compare the best scoring proposal with the current agent. The skill library persists accepted programs. The complete local system tests four terrain hypotheses per generation using matched treatment/control steps and prioritizes less-tested, frequently encountered terrain. It modifies reward and action weights by context and retains skills, learned values and terrain evidence during the layout shift.

### Evaluation and inference

We ran twelve paired training seeds per cell. Each seed's evaluation at each generation comprises 25 retention, 25 shift and 25 unseen maps. Each agent receives 84 training simulator episodes per generation, including candidate trials and terrain probes. Paired intervals resample the twelve seed-level differences, following the general recommendation to expose RL benchmark uncertainty. The comparisons are descriptive. [Agarwal et al.](https://arxiv.org/abs/2108.13264)

The primary outcome is final unseen task success. Mean checkpoint success measures navigation over the episode budget. We also inspect primitive transitions and elapsed time, safety terminations, proximity, energy, retention, accepted skills and belief state. Simulated energy and steps are in simulator units.

## 4. Results

![Unseen navigation success and terrain belief accuracy](results/benchmark/learning-curves.png)

### RQ1. Skill generation and reuse

At 50% terrain-prior corruption, the complete local arm proposed 216 skills over the twelve seeds. It admitted 33, including 14 two-phase programs. The final unseen evaluations executed a mean of 2.58 distinct skill identifiers per seed. The single-phase ablation achieved 29.3% unseen success versus the full model's 27.3%. The paired difference for the full model was −2.0 percentage points, with a 95% interval from −8.7 to +3.7. The experiment demonstrates program generation, admission and use. A navigation benefit specifically from composition remains unresolved.

### RQ2. Evolution and learning efficiency

| Agent | Supplied terrain condition | Final unseen success |
|---|---|---:|
| A · Standard RL | None | 27.3% |
| B · RL with priors | 50% incorrect | 18.3% |
| C · Evolutionary RL | None | 35.7% |
| D-local · Fixed skill library and RL | 50% incorrect | 39.7% |
| E · Complete local system | 50% incorrect | 27.3% |

C improved over A by 8.3 percentage points at generation 6 (95% paired interval +2.0 to +14.3) and by 5.7 points across the six checkpoints (+1.3 to +10.4). Mean training primitive counts were 24,923 for C and 24,926 for A. The first seed set supports evolutionary options for this comparison and budget.

E and A both completed 82 of 300 final unseen episodes in the 50% comparison. Their paired difference ranged from −5.0 to +5.3 points. E exceeded B by 9.0 points (+2.3 to +15.7) and trailed D-local by 12.3 points (−19.0 to −6.3). E also trailed the fixed-library ablation by 3.7 points, with an interval of −8.7 to +1.7. The larger architecture showed no aggregate success advantage over standard RL.

### RQ3. Belief correction

For the five supplied-prior conditions, final sign accuracy was 100% in the complete local system across all seeds. It preserved all correct supplied signs and corrected all inverted ones. The no-knowledge arm recovered all ten signs from unknown. This occurred by generation 5, when balanced probe counts gave each terrain the two deterministic observations needed by the update rule. At 50% corruption the fixed-belief ablation stayed at 50% accuracy and achieved 28.3% unseen success, within 1 point of the full agent. The recovery is direct evidence that the implemented interventions identify and revise the specified propositions in this simulator.

### RQ4. Context-sensitive objectives

The adaptive arm achieved 27.3% unseen success and the static-weight arm achieved 33.3%. The paired interval on the −6.0-point difference was −12.7 to +0.7. On low-battery unseen episodes, adaptive weights coincided with lower overall energy (14.48 versus 20.25) and a lower completion rate (8.3% versus 28.3%). Its mean hazard proximity was also higher on crowded episodes (5.28 versus 5.22 events). The fixed priorities were the stronger starting point in this study.

### RQ5. Targeted experiments and transfer

Targeted probes achieved 80.8% belief accuracy at generation 4 versus 79.2% for balanced random probe ordering. Both reached 100% by generation 5. The complete agent achieved 27.3% final unseen success versus 29.3% with randomized probe ordering (paired difference −2.0 points, interval −10.7 to +5.7).

The retained-controller arm achieved 27.3% unseen success versus 24.3% after reset (paired difference +3.0 points, interval −1.7 to +8.3). Its success on the frozen retention split fell from 36.7% before the layout shift to 30.0% at generation 6. Rooms remained difficult, with 12.3% final success for the complete agent at 50% corruption. Reliable positive transfer across fresh map families remains unverified.

### RQ6. Foundation-model reasoning and cost

The adapter connects Gemini Robotics ER 2 to the bounded proposal and validation interfaces. A live comparison requires a configured Google API credential. The run used local proposals and therefore provides no evidence about Gemini's effect or its cost. Per-run summaries report elapsed local training and evaluation time. The Gemini adapter records request latency and token usage when run. [Gemini Robotics ER 2 model card](https://deepmind.google/models/model-cards/gemini-robotics-er-2/)

### Safety and operator intervention

The local matrices recorded zero simulated collisions. All controllers operated within the same shield, which uses the simulator's exact short-horizon occupancy and can terminate a trapped episode. This result characterizes the modeled constraints. The simulation runs were unattended and contained no human intervention events by construction.

### Fresh-seed replication

We repeated all five local baseline comparisons at the primary 50% corruption setting on twelve fresh seeds with the same agents, simulator and training budget. A achieved 27.7% unseen success, B 20.7%, C 29.0%, D-local 42.0% and E 25.3%. The full model again recovered all terrain signs. E finished 2.3 points below A (95% paired interval −7.0 to +3.0) and 16.7 points below D-local (−27.0 to −6.0). C finished 1.3 points above A (−3.0 to +5.7), a smaller and more uncertain advantage than the first matrix found. The earlier 8.3-point C result should be treated as seed-sensitive. [Replication report](results/replication/REPORT.md)

### Larger simulation campaign

The follow-up campaign used 270 training episodes per generation and 48 new seeds per condition. It completed 1,296 runs and 2,099,520 training episodes, including 48 identical repeat runs for the full-agent reference. The full agent corrected every terrain sign by generation 5 in all 288 main-matrix runs, covering all prior-corruption levels. At 50% corruption its final unseen success was 29.8% versus 20.8% for ordinary RL, a paired difference of +8.9 points (95% interval +5.3 to +12.6). The fixed skill library with RL reached 39.7%, 9.9 points ahead of the full architecture. A fixed-skill ablation that retained adaptive objectives and belief correction reached 35.8%. Differences between this campaign and the smaller ones reflect a change in both seed cohort and budget. [Large simulation campaign](results/SCALE-STUDY.md)

### Matched fixed-library experiment

The fixed-library follow-up crossed static or adaptive priorities with fixed or updated terrain beliefs on 48 fresh seeds and four prior conditions. It completed 768 runs and 1,244,160 training episodes. Each of the four variants received identical navigation maps and terrain probe schedules within each seed and prior condition. The fixed-belief controls executed the same probes while withholding their measurements from the belief update. The supplied values and model estimates were the same before any accepted evidence.

At 50% corruption, static priorities achieved 41.2% unseen success with fixed beliefs and 41.8% with updated beliefs. Adaptive priorities achieved 36.8% with fixed beliefs and 34.3% with updated beliefs. Averaging across priority settings, accepting probe evidence changed success by −1.0 percentage point (95% paired interval −3.6 to +1.6). Averaging across belief settings, adaptive priorities changed success by −5.9 points (−7.8 to −3.8). The interaction was −3.1 points (−7.4 to +1.2). Belief updates corrected signs and calibrated cost magnitudes, so the update contrast covers both changes. [Matched experiment and factor effects](results/library-factorial/REPORT.md)

### Continuous-motion follow-up

A separate simulator implemented fifteen environment families and tested sequential experience across six environments. The fresh-seed comparison found 38% warehouse-return success for continual training with discovered options, 14% after resets and 52% for primitive-only continual training. The continual agents admitted bounded action programs mined from their own trajectories, but the stronger primitive-only control leaves their navigation benefit open. Frozen policies also ran in an independent MuJoCo contact engine, where their mean replication success was 58% versus 70% for the reactive control. These results characterize the upgraded simulator, whose physics, observations and task distribution differ from the grid study. [Embodied methods and results](EMBODIED.md)

## 5. Limitations and next experiments

The simulator provides exact short-horizon occupancy to the action shield. Collision and energy outcomes apply to the modeled occupancy and motion rules. Simulated sensor latency, observation noise, braking distance and slip offer ways to test robustness within the same software-only study design.

The deterministic probe makes correction identifiable by design. A stronger study would use noisy samples, changing terrain costs and confounding battery or load conditions, then compare information-based probe allocation under an incomplete budget. The present active comparator finishes all categories, which limits its ability to detect effects of ordering.

The benchmark holds episodes equal and records primitive steps. Some conditions allocate more of the budget to Q-learning because they have fewer candidate or probe rollouts. A follow-up should match primitive interactions and expand validation cases by context before tuning objective weights. The fixed-skill baseline also merits a comparison with a classical navigation planner to estimate available headroom for learning.

## 6. Conclusion

The study demonstrates evolutionary skill acquisition and reproducible correction of erroneous terrain beliefs. The full architecture's navigation advantage over ordinary RL ranged from a tie and a small deficit in the original seed sets to an 8.9-point advantage in the larger campaign. The fixed skill library outperformed the full architecture in all three comparisons. The matched fixed-library experiment reinforces the distinction between knowledge recovery and downstream task success and identifies the tested adaptive weighting rule as a source of lower success in the primary condition.

## Reproduction

The results include seed-level CSVs for the [benchmark](results/benchmark/REPORT.md), [ablations](results/ablations/REPORT.md), [fresh-seed replication](results/replication/REPORT.md), [matched budgets](results/BUDGET-STUDY.md), [large campaign](results/SCALE-STUDY.md) and [matched fixed-library experiment](results/library-factorial/REPORT.md). Per-run logs contain episode records, promotions, lineage, saved policy and knowledge. [Workspace instructions](README.md) provide the exact run commands and a replay command for checking a saved evaluation trajectory.
