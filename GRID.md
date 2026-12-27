# Grid navigation · reproduction guide

This project implements a research prototype for **Self-Correcting Evolutionary Skill Learning in Autonomous Robotic Agents Under Imperfect Prior Knowledge**. It trains and evaluates mobile navigation agents entirely in a two-dimensional, seeded simulation with terrain costs, moving obstacles, different task priorities and a layout shift. All experiments run on an ordinary computer.

- [Study design and implementation](PROTOCOL.md)
- [Paper draft and interpretation](PAPER.md)
- [Baseline and prior-corruption results](results/benchmark/REPORT.md)
- [Architecture ablation results](results/ablations/REPORT.md)
- [Fresh-seed replication](results/replication/REPORT.md)
- [Matched training-budget study](results/BUDGET-STUDY.md)
- [Two-million-episode campaign](results/SCALE-STUDY.md)
- [Matched fixed-library experiment](results/library-factorial/REPORT.md)

[Project overview](README.md) · [Continuous navigation and MuJoCo](EMBODIED.md)

## Run locally

The grid simulator and training harness use the Python standard library. Report generation uses Matplotlib. The recorded runs used Python 3.14.7 and Matplotlib 3.11.2. For the full test suite, install the [continuous dependencies](README.md#run-locally) first.

```powershell
python -m unittest discover -s tests -v
python -m robotics run --output results/new-smoke --arms A E --priors 50 --seeds 1 --budget 24 --eval-worlds 5
python -m pip install "matplotlib==3.11.2"
python -m robotics report results/new-smoke
python -m robotics replay results/new-smoke/runs/E_p50_s000
```

Each run command expects a fresh output directory. Replay loads the saved controller and knowledge, repeats its showcased scenario and checks the trace for exact agreement.

## Watch the simulator

```powershell
python -m robotics studio
```

**Robot Skill Lab** shows saved benchmark runs and live progress for each campaign. Choose a campaign, a run, then a frozen evaluation episode. Play, step or scrub through the robot's trajectory. **Probes** displays paired terrain measurements and shows which evidence was withheld from the controller. The right panel shows the primitive action, active skill, battery and terrain belief accuracy over generations. Select **scale-benchmark** or **scale-ablations** to follow the large campaign. The default showcase is the highest-utility unseen episode in that run. The episode menu also includes ordinary successful and unsuccessful worlds.

## Reproduce the recorded matrices

```powershell
python -m robotics run --output results/reproduced-benchmark --arms A B C D-local E --priors none 0 30 50 70 100 --seeds 12 --budget 84 --eval-worlds 25 --workers 8
python -m robotics report results/reproduced-benchmark
python -m robotics run --output results/reproduced-ablations --arms E E-random E-static E-fixed E-reset E-single E-no-evolution --priors 50 --seeds 12 --budget 84 --eval-worlds 25 --workers 4
python -m robotics report results/reproduced-ablations
python -m robotics run --output results/reproduced-replication --arms A B C D-local E --priors 50 --seeds 12 --seed-start 100 --budget 84 --eval-worlds 25 --workers 8
python -m robotics report results/reproduced-replication
```

Generating each matrix saves its configuration and per-seed directories. The raw episode records contain split, context, scenario seed, generation and outcomes. Each run also saves its skill lineage, promotion decisions, policy, knowledge and probe history. The report adds seed-level CSVs, paired comparisons and figures. The [review package](research/PACKAGE.md) keeps aggregate results and ten full grid run directories. Run the report command only against complete, newly generated matrices to avoid replacing original statistics with a subset.

## Gemini Robotics ER 2

The Gemini arms use Google's `gemini-robotics-er-2-preview` endpoint and validate proposals against the same bounded skill representation used by the local agents. Set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in the launch environment to run them. The key stays in the request header. The run artifacts record the model name, proposals and API usage metadata. [Gemini Robotics ER documentation](https://ai.google.dev/gemini-api/docs/robotics-overview)

```powershell
python -m robotics run --output results/gemini-pilot --arms D-local D E E-live --priors 50 --seeds 1 --budget 84 --eval-worlds 25
python -m robotics report results/gemini-pilot
```

This live pilot issues 12 Gemini requests. The delivered benchmark used local computation because no Gemini credential was configured. The automated tests validate the request contract with a mocked response.


## Large simulation campaign

The 270-episode-per-generation budget yields 1,620 training episodes per run. The main matrix has 20 arm/prior cells over 48 independent seeds. The ablations have seven cells over the same seeds and include a repeat of the full-agent reference at 50% corruption. Together they completed **2,099,520 training episodes across 1,296 runs**. Excluding the repeated reference condition gives **2,021,760 training episodes**.

```powershell
python -m robotics run --output results/new-scale-benchmark --arms A B C D-local E --priors none 0 30 50 70 100 --seeds 48 --seed-start 300 --budget 270 --eval-worlds 25 --workers 8
python -m robotics run --output results/new-scale-ablations --arms E E-random E-static E-fixed E-reset E-single E-no-evolution --priors 50 --seeds 48 --seed-start 300 --budget 270 --eval-worlds 25 --workers 4
python -m robotics report results/new-scale-benchmark
python -m robotics report results/new-scale-ablations
```

Each campaign uses separate frozen evaluation worlds for each seed. Training episodes within one run are dependent. Inference continues to use independent seed-level results.


## Matched fixed-library experiment

This follow-up holds the two hand-designed skills fixed. It crosses static versus adaptive objective weights with fixed versus updated terrain beliefs. All four arms execute the same terrain probes and receive the same number and order of training navigation maps within each seed and prior condition. Fixed-belief controls withhold the measurements from the belief update.

```powershell
python -m robotics studio --campaign library-factorial
python -m robotics run --output results/new-library-factorial --arms Library-static-fixed Library-static-updated Library-adaptive-fixed Library-adaptive-updated --priors 50 100 0 none --seeds 48 --seed-start 400 --budget 270 --eval-worlds 25 --workers 12
python -m robotics report results/new-library-factorial
```

The campaign completed 1,244,160 training episodes over 768 runs. The core comparison is final success on the unseen map family at 50% prior corruption. The simulator and GUI use local computation.
