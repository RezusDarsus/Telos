# Telos — Robot Navigation and Autonomous Skill Discovery

**Rezo Darsavelidze · Working paper, 2026** · [Citation metadata](CITATION.cff)

Telos compares two ways of spending a fixed training budget. ZER is the name used in the research materials for the skill-discovery work.


**Can a robot learn useful motion sequences without giving up too much practice time?** In this simulated six-environment curriculum, not yet. Searching for sequences first looked harmful, mostly because it displaced learning updates. With updates matched and tuned, discovery drew level with a learner using individual actions, but it gained no overall advantage and fell behind in a second simulator.

[Read the working paper](research/paper.pdf) · [Inspect the figures and data](research/figures/README.md) · [Watch the 90-second demo of the earlier study](research/demo.mp4)

![Warehouse return in the desktop viewer, with the recorded trajectory, robot state and distance trace](research/screens/warehouse.png)

The image shows one selected recording from the earlier five-seed study. Its purpose is to make the controller's behavior inspectable. All results come from simulation.

## What we found

Each learner keeps its network and experience while moving from warehouse to hospital, forest, ice, disaster and low-gravity environments. It then returns to the warehouse without further training. Every simulator step counts toward the budget, including search. Differences are in percentage points of warehouse success.

![Four planned comparisons in the training simulator and in MuJoCo](research/figures/transfer.png)

| Step | Result |
|---|---|
| [Discovery under equal steps](results/mechanism/REPORT.md), 80 seeds | Discovery trailed by 12.5 points. A learner that searched but never ran a skill trailed by 12.0. Restoring the lost updates recovered 10.7. |
| [Tuned comparison](results/final/REPORT.md), 400 new seeds | Discovery minus primitive learning was −1.4 points at 10,800 steps and 0.0 at 32,400. Any effect was small. |
| [The same policies in MuJoCo](results/crosscheck/REPORT.md) | Discovery trailed by 6.7 and 5.9 points. None of the four planned comparisons gave the same reading in both simulators. |
| [Skills switched on and off](results/masked-transfer/REPORT.md), exploratory | In the same policies, skills added 2.2 and 1.4 points in the training simulator and cost 2.5 and 2.9 in MuJoCo. |
| Hand-written controller | It reached 58.5% in the training simulator and 73.3% in MuJoCo, ahead of every learner. |

Protocols, written before each main run: [five arms](MECHANISM.md) · [tuning](TUNING.md) · [final comparison](FINAL.md) · [MuJoCo](CROSSCHECK.md)

## Earlier studies

The first matched comparison used 46 training pairs and ten maps per pair. Discovery reached 99 of 460 goals and primitive learning 173, a gap of −16.1 points (95% interval −23.9 to −8.3). It could not explain the cause. [Report](results/matched-training/REPORT.md) · [Protocol](MATCHED.md)

| Question | Evidence |
|---|---|
| Do the same trained weights benefit from using sequences at deployment? | On 500 fresh maps, five earlier continuous policies scored 50.0% with sequences available and 49.6% with them disabled. The paired 95% interval spans −12.2 to +9.6 points. [Intervention](results/followup/REPORT.md) |
| Does success transfer between physics engines? | The same policy and world gave different success outcomes in 43 of 125 comparisons for the five sequence-learning controllers. [Cross-engine results](results/transfer-validation/REPORT.md) |
| How demanding is a fixed library as a benchmark? | In a separate grid study with 48 training seeds, the full agent beat standard reinforcement learning by 8.9 points and trailed a fixed library by 9.9 points. [Grid comparison](research/figures/grid-comparison.csv) |

## Run locally

From the project root with Python 3.14, verify one saved grid trajectory using only the standard library.

```powershell
python -m robotics replay results/benchmark/runs/E_p50_s003
```

For the continuous simulator, install Python with Tk support. These Windows commands use an isolated environment. On Linux or macOS, use `.venv/bin/python` for the interpreter.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r embodied/requirements.txt
.venv/Scripts/python.exe -m embodied studio results/embodied-replication
```

Choose `lifelong_s20` and **warehouse return**. At step 30 the robot is 4.55 m from the goal. Use the arrow keys to inspect the crossing and Space to continue.

| Inspect | Launch from the project root |
|---|---|
| [Grid navigation and terrain probes](research/screens/grid.png) | `python -m robotics studio --campaign library-factorial` |
| [MuJoCo recording of the reactive baseline](research/screens/mujoco.png) | `.venv/Scripts/python.exe -m embodied studio results/mujoco-replication` |
| [Three policies on the same MuJoCo warehouse scene](research/screens/transfer.png) | `.venv/Scripts/python.exe -m embodied studio results/transfer-validation` |

## Reproduce the evidence

Rebuild the charts from saved observations and rerun the tests before launching a new experiment.

```powershell
.venv/Scripts/python.exe -m research.figures
.venv/Scripts/python.exe -m research.figures --matched
.venv/Scripts/python.exe -m research.figures --fairness
.venv/Scripts/python.exe -m unittest discover -s tests
.venv/Scripts/python.exe -m unittest embodied.test_simulation
```

To verify all 1,380 matched-study evaluations from the 92 saved checkpoints, run `.venv/Scripts/python.exe -m research.audit_matched`. This replays the primary comparison and the diagnostic with sequences disabled.

- [Grid guide](GRID.md) covers training, prior corruption, ablations and the original [grid paper](PAPER.md).
- [Continuous guide](EMBODIED.md) covers 15 environment families, continual learning, evaluation and physics.
- [Frozen intervention](FOLLOWUP.md) and [matched training](MATCHED.md) explain the two distinct tests of learned motion sequences.
- [Review package](research/PACKAGE.md) lists included data, build commands for the paper and demo, and the limits of the compact copy.
