# ZER navigation research · implementation record and original plan

## Primary goal

A robotics researcher opening ZER can see what the robot did, identify the policy and scenario, and check whether the behavior holds across independent runs. The same evidence should support a short CV entry and a reproducible research report.

## Delivered work

Start with the [project overview and launch commands](../README.md), [90-second demo](../research/demo.mp4) or [working paper](../research/paper.pdf). The two desktop viewers share a [visual theme](../studio_theme.py). Inspect the [continuous replay](../research/screens/warehouse.png), [grid experiment](../research/screens/grid.png), [recorded reactive baseline](../research/screens/mujoco.png) and [MuJoCo controller comparison](../research/screens/transfer.png). The [design review](DESIGN-REVIEW.md) records what was checked and where the labels could be clearer.

The [comparison figures and data](../research/figures/README.md) distinguish three follow-up studies. Each answers a different question.

| Study | What happened |
|---|---|
| [Matched training](../results/matched-training/REPORT.md) | With 10,800 simulator steps per agent, discovery reached 99 of 460 goals and primitive-only learning reached 173. The 46 independent pairs compare whole training strategies. |
| [Frozen-policy intervention](../results/followup/REPORT.md) | Five earlier trained policies achieved 50.0% success with sequences available and 49.6% without them. The interval includes zero. |
| [Cross-engine validation](../results/transfer-validation/REPORT.md) | On the same 25 scenarios, the two simulators disagreed on 43 of 125 outcomes for controllers trained with options. Both engines are simulations. |

The [interactive concept](replay.html) remains a single-episode reference. It shows a selected success from [lifelong_s20](../results/embodied-replication/lifelong_s20/replays.json), seed 30170004. The desktop viewers support additional runs and replay types.

The phases below preserve the original design brief and acceptance criteria. The checklists distinguish completed work from open verification.

## Phase 0 · Establish the reference

**How this serves the primary goal** — Verify the source of every reading before changing its presentation.

In the original [grid screenshot](../results/studio-preview.png), roughly 100 pixels went to a banner while the square map occupied barely two fifths of the canvas width. The original [continuous screenshot](../results/embodied-replication/studio-preview.png) compressed motion, battery, floor and contacts into one line. Both made the application name more prominent than the experiment.

| Existing behavior | Reuse and constraints |
|---|---|
| Continuous replay | [Viewer.load_run, load_episode, use_frames and seek](../embodied/studio.py#L271) load recorded states and cancel playback on changes. Keep a single frame index. |
| Map geometry | [Viewer.draw](../embodied/studio.py#L473) and [world constants](../embodied/worlds.py#L6) define aspect ratio, floor visibility, heading, negative sensor returns and the 0.18 s control interval. Preserve physical coordinates. |
| Grid replay | [episode_choices and timeline](../robotics/studio.py#L54) provide available worlds and verify recorded traces. Preserve the check, campaign polling, probe history and speed controls. |
| Simulation identity | [MuJoCo export](../embodied/physics.py#L214) saves a reactive warehouse replay. [Viewer.explore](../embodied/studio.py#L298) runs the final policy even when an earlier saved checkpoint is displayed. Make both facts visible. |

Design references applied from [Taste Workspace](https://github.com/Leonxlnx/taste-skill/tree/033b4aa63209158a6a8dd90c8a20bc2e782efbca/skills/taste-skill/subskills/workspace) and [Data Picture](https://github.com/Leonxlnx/taste-skill/tree/033b4aa63209158a6a8dd90c8a20bc2e782efbca/skills/taste-skill/subskills/data-picture). Keep the selection and frequent controls visible, connect the chart cursor to the selected frame, and give each number units and a source.

- [x] Match the preview's 47 frame distances to the recording and check its chart markup.
- [ ] Inspect the preview at 1440 and 390 px and at 125% scaling. Browser startup timed out during planning. Check keyboard focus, chart labels and layout before adopting it.
- [x] Identify a saved [missed goal](../results/embodied-replication/reset_s20/replays.json) and a [no-lidar recording](../results/mujoco-replication/replay.json). Test missing readings and a simulated floor transition in [the viewer suite](../tests/test_embodied_studio.py).

## Phase 1 · Redesign the continuous replay first

**How this serves the primary goal** — A reviewer can pause at an obstacle and read the action, speed and distance to the goal without searching the screen.

Use [the concept](replay.html) as the visual target for [embodied/studio.py](../embodied/studio.py). Retain Tkinter, ttk and Canvas for the first pass. Avoid introducing a web server or a new desktop framework.

1. Replace the navy masthead with a compact identity row. Lead with **Warehouse return**, then policy, scenario seed and simulator. Keep saved replay selection separate from **Run final policy on a new world**. Put family and seed inputs with that action.
2. Give the map the remaining width beside a 280–300 px inspector. Fit the world proportionally. Place play, previous step, next step, timeline and current step immediately below it. Collapse the inspector below the map when controls would clip.
3. Use warm gray #EFEFEA around the workspace, paper #FAFBF7 on the map, graphite #35423F for walls and deep teal #006B5E for the robot and path. Encode headings with an arrow, goals with rings, machinery with diamonds and chargers with a bolt. Keep collision boundaries accurate. Add a lidar toggle.
4. Use Segoe UI at 14–16 px equivalent and aligned numeric values in Consolas. Keep one level of dividers. Remove decorative panels, oversized titles and repeated labels. Preserve visible keyboard focus.
5. Bind speed, battery, contacts, floor, action, option and chart cursor to the same frame. Label the whole-episode distance trace as a retrospective view. Show final outcome separately from current state. Never infer zero for missing measurements.

**Acceptance test** — At step 30 the saved example shows Forward, 1.61 m/s, 67% battery, zero contacts and 4.55 m remaining. Step 46 reaches the goal. Switching runs mid-play stops the old timer. Space and arrow keys work without stealing input from the seed field. An invalid seed leaves the previous replay intact.

## Phase 2 · Bring the grid and MuJoCo views into the same design

**How this serves the primary goal** — Each view identifies what was simulated and how the episode was selected.

Extract shared spacing, fonts, colors and transport behavior after Phase 1 works. Keep [grid rendering](../robotics/studio.py#L510) separate from [continuous rendering](../embodied/studio.py#L473). Reclaim vertical space for the square grid. Use spare horizontal space for probe evidence and training history. Label grid battery in simulation units. Label the axes of belief accuracy by generation and percentage.

- Label the highest-utility grid example **Selected showcase**. Offer ordinary successes and failures through the existing episode selector.
- Identify the supplied MuJoCo replay as **Reactive baseline · recorded top-down replay**. Hide unavailable controls. Require explicit controller metadata for future learned replays.
- Keep campaign completion separate from episode progress. Preserve access to withheld probe evidence.

**Acceptance test** — Open all three launch modes in Phase 5. Check a long run name, an empty campaign, an incomplete run and a trace mismatch. Every view retains its original controls where supported. No learned-policy label appears on the reactive recording.

## Phase 3 · Make the research result visible

**How this serves the primary goal** — Someone reviewing a successful replay can immediately check how representative it is.

Build a separate comparison figure and exact-value table for [the scale benchmark](../results/scale-benchmark/metrics.csv). Filter to generation 6, unseen maps, all contexts and the conditions in [the scale report](../results/SCALE-STUDY.md). Hold the full agent as the reference. Show paired differences and 95% intervals around a zero line, with success rates in an adjacent column.

| Comparison | Expected result |
|---|---|
| Full system versus standard RL without priors | +8.9 percentage points, interval +5.3 to +12.6 |
| Full system versus fixed skills with RL, both at 50% incorrect priors | −9.9 points, interval −13.7 to −6.1 |

Keep the [five-seed continuous replication](../results/embodied-replication/REPORT.md) separate. Show each seed and explain that warehouse return averaged 38% with discovered skills and 52% with primitive actions alone. Keep the [MuJoCo validation](../results/mujoco-replication/REPORT.md) separate again. Each policy saw ten scenarios per engine.

**Acceptance test** — Recompute each difference from unrounded seed pairs. Confirm 48 matched grid seeds and five continuous seeds. Do not pool simulator types, count episodes as independent training seeds or describe a selected replay as a random sample.

## Phase 4 · Test one research question

**How this serves the primary goal** — The portfolio demonstrates how a surprising result led to a controlled follow-up.

**Question** — When the robot returns to the warehouse, do discovered motion sequences improve success beyond retaining network weights and experience?

1. Before training, extend [the protocol](../PROTOCOL.md) with one primary outcome, warehouse return success. Use the existing [lifetime curriculum](../embodied/lifetime.py#L49). Define the smallest useful improvement and use pilot variation in paired seed differences to choose the replication size. Reserve fresh seeds.
2. Compare continual learning with options against primitive-only continual learning. Match simulator interactions including option selection and validation, record gradient updates, and report runtime separately. Add a diagnostic evaluation of the same final policy with options disabled on identical warehouse maps. The existing masked post-stage evaluation covers the current family.
3. Report paired intervals, contacts, option usage and failures. Include an example where a candidate was rejected. Keep the reset control as context for memory retention. Avoid attributing all benefits of retention to skills.
4. Evaluate both continual regimes and the reactive controller on the same fresh MuJoCo scenarios. Record policy identifiers and seeds with every replay. Report disagreement between engines and keep hardware claims out of the paper.

**Acceptance test** — Archive a manifest, per-seed data and analysis command. Interpret an inconclusive result explicitly. Defer additional environments and hardware until this comparison is reproducible.

## Phase 5 · Verify and package for applications

**How this serves the primary goal** — A reviewer can reach the evidence from a CV link and rerun a small example independently.

Run from the project root using the environments described in [README](../README.md) and [EMBODIED](../EMBODIED.md).

```powershell
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m unittest embodied.test_simulation
.venv/Scripts/python.exe -m embodied studio results/embodied-replication
.venv/Scripts/python.exe -m embodied studio results/mujoco-replication
.venv/Scripts/python.exe -m robotics studio --campaign library-factorial
```

- [x] Add [continuous](../tests/test_embodied_studio.py) and [grid](../tests/test_grid_studio.py) viewer tests covering replay controls, provenance, unavailable readings, invalid inputs and trace mismatches. Review all four desktop captures at 1280 × 720.
- [x] Check all four desktop modes at 1280 × 720 and 1920 × 1080 with 100% and 125% Tk scaling. The original tests still pass.
- [ ] Have an independent human reviewer identify the policy, simulator, outcome and comparison baseline in under a minute. Record ambiguities and revise labels.
- [x] Include the question, figure, replay instructions and small reproduction command in the local [README](../README.md). Provide [compact package extraction instructions](../research/PACKAGE.md) and dependencies.
- [ ] Confirm a clean installation and reproduction without access to the original project environment.
- [x] Prepare a [working paper with limitations and references](../research/paper.md) and a [90-second demonstration covering success and failure](../research/demo-notes.md). The [original grid paper](../PAPER.md) remains a separate historical study. External publication and authorship credit are separate decisions.
