# Matched interaction study

Protocol written before running development seed 98. The development pair is excluded from the study and used to check timing, accounting and file integrity. Training seeds 100 through 145 inclusive are reserved for the main analysis. Use one paired contrast and retain all seeds, including failures.

## Primary endpoint

Estimate the difference in warehouse return success between continual learning with option discovery and a primitive-only continual learner. For each training pair, evaluate both policies on ten identical warehouse test maps, each unique to that seed. Freeze the final warehouse hint and controller, including the last stage's option blocks as in the original lifetime test. Also evaluate the same options-trained policy with all options masked on these maps as a secondary diagnostic. No return updates, reward tuning or model selection use test data.

A 10 percentage point difference is the chosen practical threshold, equivalent to one additional goal in ten attempts. The earlier replication (`results/embodied-replication/checkpoints.csv`, stage 5, seeds 20–24) gave paired differences of +20, −20, 0, −30, −40 percentage points and sample standard deviation 24.083 points. A two-sided normal approximation for 80% power at 5% size gives ceil(((1.960 + 0.842) × 24.083 / 10)²) = 46 training pairs. This is an uncertain planning estimate based on five pairs from a different budget. Report a 95% percentile interval from 20,000 bootstrap samples of whole seed pairs with replacement (NumPy RNG seed 7294). Do not treat episodes as independent units.

## Allocation

Use the six families in `embodied.worlds.LIFETIME`, paired network initialization and world streams from `embodied.lifetime.seeds_for`. Each policy gets exactly 1,800 calls to NavigationEnv.step per family, including twelve calibration steps. Train to step 900, then to 1,800. Shorten the final navigation episode of each half as needed and bootstrap timeouts as in the original learner. Decay exploration by total stage steps from 0.55 to 0.15 at episode boundaries. No curriculum map is repeated within a stage. Separate train, test, assay, guard, selection and validation streams.

The original development design (superseded before the main run, see amendment below) allowed up to 300 steps on the initial transfer screen and 700 steps on a single midpoint discovery round using the original proposal rules. Count every search step, including both branches of copied environments. If a screen exhausts its allowance, discard its decisions and keep its cost. The primitive control spends those steps on navigation. Both arms retain networks, replay and optimizers. This experiment compares allocation strategies, with potentially different map counts, gradient counts and wall times. It is a new finite-budget design, not a repeat of the original episode-matched curriculum.

## Reproduce the analysis

Read [the main report](results/matched-training/REPORT.md) or rebuild it from the supplied main-study records and checkpoints.

```powershell
.venv/Scripts/python.exe -m embodied.matched results/matched-training --report-only
```

The main study saves compact inference checkpoints containing the network, options, blocked indices and warehouse mobility hint. These omit optimizer state and replay buffers. They are not resumable Learner.save training snapshots.

## Train again

Use fresh directories. These commands do not overwrite the recorded evidence.

```powershell
.venv/Scripts/python.exe -m embodied.matched results/matched-training-new-dev --development
.venv/Scripts/python.exe -m embodied.matched results/matched-training-new --workers 5
```

Each output directory includes the pre-run manifest, individual pair records and inference checkpoints and an accumulating CSV. A completed main run also writes a final report. Only the complete run supports the primary interval. Separate evaluation calls are reported outside the training budget. The simulator and saved policies provide no evidence of physical-robot performance.

## Amendment before the main allocation

Development seed 98 exposed a budget failure. All six discovery rounds hit the 700-step limit. Its controller could never admit a skill. The main study therefore uses two selection and two validation maps, scoring the first four eligible starts per candidate. With up to 14 candidates, one validation score and five primitives per branch, this costs at most 172 + 15 × 4 × 5 × 2 = 772 steps. Allow 780. A transfer check with four maps and up to six programs costs at most 172 + 6 × 4 × 5 × 2 = 412 steps. Allow 420. Eligibility, minimum sample counts, score thresholds, mutation and transfer criteria remain unchanged. The exact 1,800-step stage budget is unchanged. A second development run uses seed 99, excluded from the 46 main pairs. The current --development command selects seed 99. Seed 98 is retained for audit under results/matched-training-dev. Use results/matched-training-dev2 to reproduce the amended calibration.

The amended seed 99 run took 30.3 seconds including worker setup. No search exhausted its allowance. The learner admitted one option in the hospital and invoked options 3.7 times per warehouse evaluation on average. This confirms the revised protocol permits deployment. Neither development pair enters the main analysis.
