# Related work notes

Working notes for the paper revision, gathered 27 December 2026. "Read" means the relevant sections were read in the original. "Lead" means only a search summary was seen, so check the paper before citing it.

## Closest prior work

**Jong, Hester and Stone, [The Utility of Temporal Abstraction in Reinforcement Learning](https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/AAMAS08-jong.pdf), AAMAS 2008. Read: abstract, sections 3.4 to 4.1, conclusion.**
In a grid world, an agent that learned options through experience replay beat Q-learning. A second agent spent the same number of replay updates on its ordinary value function, with no options, and improved just as much. The authors conclude that the benefit of options is easily conflated with the benefit of the technique used to obtain them, and that adding options can also worsen learning.

This already makes the general point that option comparisons need matched updates. We must cite it early and must not claim that idea as new.

**Nachum et al., [Why Does Hierarchy (Sometimes) Work So Well in Reinforcement Learning?](https://arxiv.org/abs/1909.10618), 2019. Read: sections 5.1 to 5.3 and implementation details.**
Separates the claimed benefits of hierarchy on simulated locomotion, navigation and manipulation tasks, and attributes most of them to exploration. It trains a flat "shadow agent" partly on the hierarchical agent's experience. Our `shadow` arm is different: it pays for search and never executes a skill. Rename ours in the paper to avoid confusion.

**Liu and Jing, [When Do Options Help?](https://arxiv.org/abs/2609.05508), 2026 preprint. Read: abstract and introduction.**
Finds that option-critic's gains from adding options do not come from temporal abstraction.

## What appears to remain ours

| Prior work | This project |
|---|---|
| Options look *better* than they are, because learning them brings extra updates | Discovery looks *worse* than it is, because searching takes updates away |
| Option learning reuses stored experience | Candidate skills are tested in simulator steps charged to the same budget |
| Averages over 50 runs in a tabular grid world (Jong et al.) | Pre-written protocol, 80 paired seeds with intervals, a neural learner and a six-stage curriculum |

No paper found so far reports the opposite-direction effect. That is the result of six searches, not a systematic review. Write "we are not aware of", never "first".

## Leads to read before citing

- Nikishin et al., [The Primacy Bias in Deep Reinforcement Learning](https://arxiv.org/abs/2205.07802), 2022. More updates per step can cause overfitting to early experience. Relevant if high update levels hurt in our tuning.
- [SPEQ](https://arxiv.org/abs/2501.08669), 2025. Compares methods at similar numbers of gradient updates.
- [Options Discovery with Budgeted Reinforcement Learning](https://arxiv.org/abs/1611.06824), 2016. Charges the agent for computing options.
- [Option Discovery in the Absence of Rewards with Manifold Analysis](https://arxiv.org/abs/2003.05878), 2020. Counts the primitive steps inside options.
- [RL Skill Theory](https://arxiv.org/abs/2406.07897), 2024. When skills help, in theory.
