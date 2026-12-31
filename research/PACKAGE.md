# Review package

Run `python -m research.package` from the project root to create `dist/Telos-I.zip`. Extraction creates a single `Telos-I` folder. Open [the overview](../README.md) there and run commands from that folder. Each archive contains a SHA256SUMS file covering every other file. The packaging command uses the Python standard library.

## What travels with the code

- All 46 matched pairs, including the step ledger, map assignments, per-seed observations and inference checkpoints. The two development seeds do not enter the main analysis.
- All 20 replication controllers, their original final checkpoints, summary records, saved episodes and evaluations. The frozen intervention and physics comparisons use unmodified checkpoint files. Pilot tables and one pilot recording support the historical ROS example.
- The paired 25-world cross-engine test, original MuJoCo reports and three warehouse traces with controller provenance. The desktop viewer plays top-down recordings. The XML scene is separate.
- Aggregate grid metrics and comparisons, plus ten complete run directories. The benchmark example is E, seed 3. The large benchmark includes A, D-local and E at seed 300. The large ablation includes E and E-no-evolution at seed 300. The fixed-library experiment includes all four combinations at seed 400 with half of supplied beliefs incorrect.
- Reports, per-seed tables, contrasts and manifests for the five-arm, tuning, final, MuJoCo, skills-off, retest, diagnosis, forward-repeat and search-cost studies. Their trained policies and raw episode records are not in the archive because of their size. They are in the [full repository](https://github.com/RezusDarsus/Telos).
- Reproduction scripts, tests, figures, screenshots, paper and video. The [interactive initial design](../plans/replay.html) is a standalone example with a selected continuous trajectory.

Original manifests and audits describe the entire recorded campaigns. The compact archive omits most grid episode logs, intermediate continuous training snapshots and the Python environment. The grid viewer can therefore show fewer local runs than the manifest lists. Generate a fresh full matrix with [the grid guide](../GRID.md) before rebuilding aggregate grid reports. Never overwrite recorded reports from a partial local run set.

## Regenerate media

The saved files can be viewed without training. For rebuilding media, the optional dependency file includes the simulator requirements. The recorded environment used Python 3.14, PyTorch 2.14, NumPy 2.5.2, Gymnasium 1.3, MuJoCo 3.8, Pillow 13 and Matplotlib 3.11.2 on Windows. Run the commands below from a fresh extraction with a virtual environment, using the same environment for every command.

```powershell
.venv/Scripts/python.exe -m pip install -r research/requirements-media.txt
.venv/Scripts/python.exe -m research.figures
.venv/Scripts/python.exe -m research.figures --matched
.venv/Scripts/python.exe -m research.figures --fairness
.venv/Scripts/python.exe -m research.contrasts
.venv/Scripts/python.exe -m research.build_paper
.venv/Scripts/python.exe -m research.demo
```

Capture the desktop windows on Windows with `.venv/Scripts/python.exe -m research.capture_viewers --mode warehouse grid mujoco transfer`. This opens the viewers for capture. Regenerating media replaces those files in the current copy. Building the paper also needs the [Tectonic](https://tectonic-typesetting.github.io) LaTeX compiler, tested with version 0.17.0.

## Recheck the frozen experiments

Use fresh output folders. These commands reuse the final checkpoints and do not modify the original results.

```powershell
.venv/Scripts/python.exe -m embodied.followup results/new-followup
.venv/Scripts/python.exe -m embodied.validate_transfer results/new-transfer
```

The [matched training protocol](../MATCHED.md) specifies a separate experiment that trains new policies. Use a fresh output path when reproducing it.
