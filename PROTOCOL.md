# Study protocol

This document specifies the original grid study. The later experiments have separate protocols for [continuous navigation](EMBODIED.md), [disabling learned sequences on frozen policies](FOLLOWUP.md), [matched training interactions](MATCHED.md) and [cross-engine evaluation](results/transfer-validation/protocol.json). Each reports its own sampling units and outcomes.

## Scope and research questions

This experiment asks whether evolving bounded navigation programs and testing inaccurate terrain beliefs improves mobile navigation over a conventional reinforcement-learning baseline. The study is designed to run entirely in software, using an abstract navigation simulator. Its evidence applies to the benchmark's map generators, coarse perception, modeled robot dynamics and cost model.

| Question | Operational test |
|---|---|
| RQ1. Can simple primitives lead to useful skills? | Track generated programs, independent validation, accepted programs, composition and held-out use. |
| RQ2. Does evolution improve learning efficiency? | Compare C with A and E with E-no-evolution. Use mean success across the six equal-episode checkpoints and report primitive-step counts. |
| RQ3. Can the agent correct inaccurate prior knowledge? | Compare E with B and E-fixed. Track recovery of incorrect beliefs and preservation of correct ones across corruption levels. |
| RQ4. Do adaptive objectives improve performance? | Compare E with E-static, including context-specific success, energy, time and hazard proximity. |
| RQ5. Do targeted experiments improve generalization? | Compare E with E-random and inspect accuracy during intermediate generations. |
| RQ6. Does Gemini improve learning at acceptable cost? | Compare live D with D-local and E-live with E. Measure API latency and token usage alongside twin interactions and held-out performance. |

## Architecture

```mermaid
flowchart TD
    P[Terrain beliefs and objectives] --> Q[RL option selector]
    O[Relative goal and obstacle observations] --> Q
    S[Evolutionary skill proposals] --> X[Selection rollouts]
    G[Gemini ER 2 proposals when configured] --> X
    X --> V[Paired validation against incumbent]
    V -->|Accepted| L[Skill library]
    L --> Q
    Q --> A[Primitive action shield]
    A --> T[Navigation simulator]
    T --> O
    T --> R[Reward and encounter counts]
    R --> Q
    R --> H[Prioritize uncertain terrain beliefs]
    H --> I[Matched terrain interventions]
    I --> P
```

The robot turns, moves forward or backward, stops, and receives relative goal information and nearby obstacle signals. Each terrain category has a deterministic forward energy cost. Maps reserve a connected corridor from start to goal and vary in wall layout, terrain, obstacle patrols and task context. The simulator varies the objective setting across normal, low-battery, urgent, crowded and unfamiliar tasks. Low battery also reduces available energy, and crowds increase the number of obstacle patrols.

**Fixed constraints.** The action shield uses the twin's current and next obstacle occupancy, static obstacles, bounds and battery estimates to filter action choices. The controller's clearance feature uses constant-velocity extrapolation from observed hazard positions. The shield can end an episode when it finds no admissible action. These terminations count as unsuccessful trials. The reported collision count reflects this modeled shield and its privileged lookahead.

**Control and evolution.** The primitive Q-learning arms share the coarse state representation and action shield. A state contains heading, relative goal bearing, safe forward/backward flags, near-hazard presence and task context. Prior-assisted arms add a fixed action-score heuristic that includes predicted energy. A skill is one or two phases of an allowlisted continuous feature-weight vector and two to five primitive action steps. A phase chooses among shield-filtered actions at each step. Evolution initializes programs, retains parents from the previous candidate population and library, crosses weight segments and mutates weights and phase durations. The RL controller learns when to invoke validated options using discounted option returns. From generation 5, evolutionary candidates can compose multiple phases. E-single keeps one phase.

**Skill acceptance.** Three evolutionary proposals compete on the same two selection worlds per generation. The winning skill must outperform the current selector by more than 0.20 mean utility on four distinct matched validation worlds, match or exceed incumbent success count, and register zero simulated collisions. The small selection and validation batches emphasize a subset of task contexts. Frozen evaluation covers all five. Candidate programs run on their own during selection and validation, while an admitted program competes with primitives and other library entries under the RL selector at runtime. This distinction limits claims about whether admission itself causally improves the combined policy.

**Knowledge correction.** The ten revisable hypotheses state whether a terrain category costs less or more energy than nominal. Corruption flips exactly 0, 3, 5, 7 or 10 signs per seed, and a separate condition initializes all signs as unknown. All prior-assisted arms retain the same task heuristic in the unknown condition. E autonomously instantiates a predefined matched counterfactual experiment by selecting the terrain category, moving one step on the treatment tile, and comparing energy with the same move on a nominal tile. Priorities use fewest trials first and prefer categories encountered more often by the policy. E-random balances the same trial counts and randomizes the tie order. Beliefs update after two measurements. This protocol evaluates targeted hypothesis selection in a deterministic simulator with an identified intervention. It does not test open-ended discovery of experimental apparatus or hypotheses.

**Adaptive objectives.** Context changes the relative weight of elapsed steps, energy, obstacle proximity and novelty in training rewards and skill decisions. An additional energy emphasis applies below the battery threshold. The held-out comparison uses common externally measured endpoints across arms. Skill-promotion utility is fixed across arms. Operator actions are recorded as zero by construction in unattended simulation. Shield interventions are separate.

**Memory and transfer.** Beliefs, experiments, skill phase programs, ancestry and option values are serialized. Generations 1–3 train on scatter layouts and generations 4–6 train on rooms. The retention and shift evaluation sets stay fixed for all six checkpoints. E-reset retains accumulated terrain evidence and resets the Q table, skill library and evolutionary parents when training switches to rooms. The comparison measures the combined effect of carrying those policy components forward.

## Generation targets

Generation 0 supplies movement and perception. Across generations 1–4 the controller is evaluated on avoidance, path progress, hazard forecasting and energy performance under the same action primitives. These capabilities share the same feature interface throughout the study. Generations 5 and 6 allow composition and test continued transfer to the held-out crossing family. The generation numbers index training cycles. Each target requires independent outcome evidence.

## Study matrix

| Arm | Description |
|---|---|
| A | Primitive Q-learning |
| B | Q-learning with geometric and terrain priors |
| C | Evolutionary options and RL with no supplied priors |
| D-local | Prior-assisted RL with two locally defined library skills |
| D | D-local with live Gemini proposals and paired admission |
| E | Local complete architecture with evolutionary options, probes and context-specific priorities |
| E-live | E with Gemini replacing one evolutionary proposal per generation |
| E-random | E with balanced random probe ordering |
| E-static | E with fixed objective weights |
| E-fixed | E with corrections and their probes disabled |
| E-reset | E with learned controller and skills reset at the layout shift |
| E-single | E with single-phase genomes |
| E-no-evolution | E with fixed initial skills and no evolutionary proposals |

The local benchmark used 12 seeds per cell and all six prior conditions for B, D-local and E. A and C have one no-prior cell each because their behavior is invariant to supplied terrain signs. The ablation matrix used the 50% condition and the same 12 seeds. A fresh-seed replication reused all five local baseline arms and the 50% condition with seeds 100–111. A matched budget study used seeds 200–207, 84 versus 168 episodes per generation, and 40 test worlds per split. A subsequent campaign used seeds 300–347, 270 episodes per generation, 25 test worlds per split, and the original five local baseline arms and seven ablation variants. Both follow-up studies used the same six-generation schedule and unchanged agents. D and E-live require API access.

## Evaluation

- Every run received 84 training twin episodes per generation for six generations. Each treatment/control probe consumes two episodes. Candidate selection and both sides of validation also count. The remaining budget goes to RL. Episode matching does not equalize primitive transitions or wall time.
- Per checkpoint, each seed has 25 frozen worlds on each of three splits. Retention uses unseen scatter maps, the shift split uses rooms, and the unseen split uses a larger crossing-wall family. Training, candidate selection, candidate validation and final evaluation have disjoint seed ranges. Frozen evaluation never updates policies or selects candidates.
- Navigation endpoints include success, primitive steps, energy, collision frequency, proximity count, safety terminations and distinct executed skill identifiers. Energy and time on successful trajectories are also provided. The skill count measures behavioral program usage by identifier and does not measure trajectory-level behavioral diversity.
- Knowledge endpoints include sign accuracy over all ten categories, coverage, correction recall and preservation of initially correct beliefs. Recall and retention are undefined when their respective denominator is zero.
- Computational endpoints are local elapsed train/evaluation wall time and actual training episodes and primitive steps. Parallel workers share the host, so elapsed time comparisons are descriptive. The live adapter records token usage for future Gemini comparisons.
- Statistical comparisons use paired seeds. The descriptive 95% intervals resample seed-level values with replacement 2,500 times. They exclude model, hardware and map-family uncertainty and have no multiplicity adjustment. A claim of improvement should also hold in a fresh, independently seeded replication.


## Matched probe follow-up

Four fixed-library agents cross static and adaptive priorities with fixed and updated terrain beliefs. The experiment uses seeds 400–447 and four terrain-prior conditions with 0%, 50%, or 100% incorrect signs, or no supplied beliefs. Each run receives 270 episodes per generation for six generations. Each generation allocates eight episodes to four matched treatment/control pairs and the remainder to navigation RL. A seed-shuffled terrain permutation repeats across generations. The four agents share map order, probe order, measured treatment and control costs, and the same primitive budget for probes.

The controller uses only supplied cost estimates in the fixed-belief arms. The updated-belief arms change both the terrain sign and the estimated energy magnitude after two probes per material. At 0% corruption, the sign is initially correct, which gives a diagnostic comparison for magnitude calibration. In the unknown condition, agents start with a nominal estimate for all terrain categories.

The primary endpoint is generation-6 success on the unseen family at 50% corruption. Correction and priority main effects average the two within-factor differences per seed. The interaction is the correction effect under adaptive weights minus the correction effect under static weights. Secondary results by context and prior condition are exploratory. Uncertainty intervals resample the matched seed-level differences.
