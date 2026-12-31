# Telos I — Robot navigation, reinforcement learning and skill discovery

**Rezo Darsavelidze** · Working paper, 2026 · [Read the paper](research/paper.pdf) · [Cite this work](CITATION.cff)

Can a robot learn useful motion sequences without giving up too much practice time? In this simulated six-environment curriculum, searching for sequences first looked harmful, mostly because it displaced learning updates. With updates matched and tuned, discovery drew level with a learner using individual actions. It gained no overall advantage, and it fell behind in a second simulator. Later tests traced most of the cost of running skills there to following a fixed sequence without choosing again. Most discovered skills only repeated the forward command, and two such repeats given from the start did better than the search. Discovery also trailed in the second simulator with its skills switched off, and this part appears to come from the search itself, which takes the place of practice.

![Warehouse return in the desktop viewer, with the recorded trajectory, robot state and distance trace](research/screens/warehouse.png)

The image shows one selected recording from an earlier five-seed study, also shown in the [90-second demo](research/demo.mp4). All results come from simulation, and the paper has not been peer reviewed. The viewer and some older files use the project's former name, ZER.

## Results

Each learner keeps its network and experience while moving from warehouse to hospital, forest, ice, disaster and low-gravity environments. It then returns to the warehouse without further training. Every simulator step counts toward the budget, including search. Differences are in percentage points of warehouse success.

![Four planned comparisons in the training simulator and in MuJoCo](research/figures/transfer.png)

| Study | Result |
|---|---|
| [Discovery under equal steps](results/mechanism/REPORT.md), 80 seeds | Discovery trailed by 12.5 points. A learner that searched but never ran a skill trailed by 12.0. Restoring the lost updates recovered 10.7. |
| [Tuned comparison](results/final/REPORT.md), 400 new seeds | Discovery minus primitive learning was −1.4 points at 10,800 steps and 0.0 at 32,400. Any effect was small. Most discovered skills (60% and 70%) only repeated the forward command. |
| [The same policies in MuJoCo](results/crosscheck/REPORT.md) | Discovery trailed by 6.7 and 5.9 points. None of the four planned comparisons led to the same conclusion in both simulators. |
| [Skills switched on and off](results/masked-transfer/REPORT.md), exploratory | In the same policies, skills added 2.2 and 1.4 points in the training simulator and cost 2.5 and 2.9 in MuJoCo. |
| [Corrected physics reading](results/retest/REPORT.md), later study | Policies had used an acceleration reading from the training simulator. Correcting it did not explain the loss: discovery still trailed by 7.0 and 5.5 points. |
| [Speed, stopping and other environments](results/diagnosis/REPORT.md), later study | Robot speed explains part of the loss in MuJoCo. Letting skills stop near obstacles gained 1.3 and 1.1 points, but skills still gave no benefit there. Across five other environments, discovery trailed by 2.8 points in MuJoCo at both budgets. |
| [Two given skills instead of a search](results/repeat/REPORT.md), 400 further seeds | Given forward repeats beat discovery by 10.1 and 5.6 points in the training simulator, and by 8.3 in MuJoCo at 10,800 steps. At 32,400 steps in MuJoCo the difference was small, and both trailed primitive learning. On these new learners, discovery again trailed in MuJoCo, by 6.8 and 7.0 points. |
| [The cost of searching](results/gap/REPORT.md), 3,600 more learners | Taking the lost updates away from a primitive learner cost 11.3 points, 95% of the loss from searching. In MuJoCo, a learner that searched but never ran a skill trailed by 4.8 points, and training with skills added no clear loss. The planned rule for naming the source of the gap was narrowly missed, so that reading is formally unresolved. |
| Hand-written controller | In the warehouse it reached 58.5% in the training simulator and 73.3% in MuJoCo, ahead of every learner. In the disaster area, learners did better. |

Each main study had a written protocol before it ran: [five arms](MECHANISM.md), [tuning](TUNING.md), [final comparison](FINAL.md), [MuJoCo](CROSSCHECK.md), [retest](RETEST.md), [speed, stopping and other environments](DIAGNOSIS.md), [given repeats](REPEAT.md) and [the cost of searching](GAP.md). The paper's [technical appendix](research/appendix.md) covers the simulator, learner, skill search and statistics.

## Check the results

These commands use the saved data and need no training. They were run on Windows with Python 3.14. On Linux or macOS, use `.venv/bin/python`.

```powershell
git clone https://github.com/RezusDarsus/Telos.git
cd Telos
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r research/requirements-media.txt
.venv/Scripts/python.exe -m research.contrasts --check
.venv/Scripts/python.exe -m unittest discover -s tests
.venv/Scripts/python.exe -m unittest embodied.test_simulation
```

`research.contrasts --check` recomputes every table of results in the appendix from the per-seed results. To rebuild the figures and the paper:

```powershell
.venv/Scripts/python.exe -m research.figures --fairness
.venv/Scripts/python.exe -m research.contrasts
.venv/Scripts/python.exe -m research.build_paper
```

The paper is typeset with LaTeX. The last command needs the [Tectonic](https://tectonic-typesetting.github.io) compiler on the PATH, tested with version 0.17.0.

Each protocol lists the command that repeats its study. Use a new output folder so that the recorded results stay intact. The exact package versions are in [environment.txt](research/environment.txt).

## Explore the recordings

| Recording | Command |
|---|---|
| Continuous navigation. Choose `lifelong_s20` and **warehouse return**. | `.venv/Scripts/python.exe -m embodied studio results/embodied-replication` |
| [Three policies on the same MuJoCo warehouse map](research/screens/transfer.png) | `.venv/Scripts/python.exe -m embodied studio results/transfer-validation` |
| [Grid navigation and terrain probes](research/screens/grid.png) | `python -m robotics studio --campaign library-factorial` |

The viewers need Python with Tk support. The arrow keys step through a recording and Space plays it.

## Repository guide

| Path | Contents |
|---|---|
| [research/](research/paper.md) | Paper, appendix, [figures and their data](research/figures/README.md), statistics code |
| [embodied/](EMBODIED.md) | Simulator, learners, study runners and MuJoCo model |
| results/ | Reports, per-seed records and trained policies for every study |
| [robotics/](GRID.md) | The earlier grid study and its [paper](PAPER.md) |
| tests/ | Tests, including checks that the paper's numbers match the saved results |

## Earlier studies

The first matched comparison used 46 training pairs and ten maps per pair. Discovery reached 99 of 460 goals and primitive learning 173, a gap of −16.1 points (95% interval −23.9 to −8.3). It could not explain the cause. See the [report](results/matched-training/REPORT.md) and [protocol](MATCHED.md).

| Question | Evidence |
|---|---|
| Do the same trained weights benefit from using sequences at deployment? | On 500 fresh maps, five earlier continuous policies scored 50.0% with sequences available and 49.6% with them disabled. The paired 95% interval spans −12.2 to +9.6 points. [Report](results/followup/REPORT.md), [protocol](FOLLOWUP.md) |
| Does success transfer between physics engines? | The same policy and world gave different success outcomes in 43 of 125 comparisons for the five sequence-learning controllers. [Report](results/transfer-validation/REPORT.md) |
| How demanding is a fixed library as a benchmark? | In a separate grid study with 48 training seeds, the full agent beat standard reinforcement learning by 8.9 points and trailed a fixed library by 9.9 points. [Data](research/figures/grid-comparison.csv) |

To verify all 1,380 evaluations of the matched study from its 92 saved checkpoints, run `.venv/Scripts/python.exe -m research.audit_matched`. The [review package guide](research/PACKAGE.md) describes a compact archive of the project.

## License

The code and data are available under the [Apache 2.0 license](LICENSE).
