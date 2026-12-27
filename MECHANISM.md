# Why does skill discovery lose? · five-arm protocol

Written before any main-study seed was run. Simulation only. No physical robot is available, so no result here is evidence about hardware.

## Question

The [matched study](MATCHED.md) found that option discovery trailed primitive-only learning by 16.1 points under an equal simulator-step budget. It could not say why. This study separates three explanations: steps diverted to search, search experience that is discarded, and fewer gradient updates.

An exploratory split of that study motivated this one. The 21 of 46 discovery learners that never admitted a skill still trailed by 20.0 points. That split was made after seeing the data and conditions on a training outcome, so it is a hypothesis here, not evidence.

## Arms

Every arm receives exactly 1,800 simulator steps in each of the six lifetime stages, including calibration, transfer screening and discovery. Arms within a seed share network initialization, training map streams, search maps and test maps.

| Arm | Searches | Can execute skills | Search steps enter replay | Gradient updates |
|---|---|---|---|---|
| `primitive` | No | No | n/a | One per five decisions |
| `discovery` | Yes | Yes | No | One per five decisions |
| `reuse` | Yes | Yes | Yes, as primitive transitions | One per five decisions, counting stored search transitions |
| `updates` | Yes | Yes | No | Raised to the `primitive` arm's schedule |
| `shadow` | Yes | Never, in training or testing | No | One per five decisions |

- `primitive` and `discovery` repeat the earlier study's two learners. The code must reproduce the saved seed 100 records exactly before the main run.
- `reuse` stores every step taken in transfer screening and discovery, from both the candidate and baseline branches. The updates these transitions earn run when that search ends, so the policy is fixed while candidates are being scored. This arm changes both the data and the update count.
- `updates` catches up after each navigation episode to the number of updates `primitive` would have made after the same number of non-calibration steps. The extra updates resample existing experience.
- `shadow` keeps a skill library and pays for screening it, but its controller never sees a skill.

## Analysis

The outcome is success over 50 warehouse maps per seed, evaluated after the final stage with a frozen greedy policy. The training seed is the unit of analysis. The first ten maps are the ones the earlier study's allocation rule would give.

Three primary contrasts, in percentage points:

1. **Cost of search** is `shadow` minus `primitive`.
2. **Value of reusing search experience** is `reuse` minus `discovery`.
3. **Value of matched updates** is `updates` minus `discovery`.

Report percentile intervals from 20,000 bootstrap samples of whole seeds (NumPy seed 7294). Each primary contrast gets a 95% interval and a Bonferroni-adjusted 98.33% interval. A primary effect is called resolved only if its adjusted interval excludes zero. An interval that includes zero is reported as unresolved, not as no effect.

Secondary contrasts carry unadjusted 95% intervals: `discovery` minus `primitive` (replication), `discovery` minus `shadow` (value of being able to execute skills), and `reuse` and `updates` each minus `primitive`. For the arms with skills, the same weights are also tested with skills masked. The hand-written reactive controller runs on the same maps as a reference.

## Sample size

The earlier paired differences had a standard deviation of 27.2 points on ten maps per seed. Detecting 10 points with 80% power at a two-sided 5%/3 level needs about 78 seeds under a normal approximation. The main study uses 80 seeds, 200 through 279, and 50 maps rather than ten, which reduces measurement noise. Development seed 97 is excluded. All main seeds are retained. There is no interim analysis or early stopping.

## Run

```powershell
.venv/Scripts/python.exe -m embodied.mechanism results/new-mechanism-dev --development
.venv/Scripts/python.exe -m embodied.mechanism results/new-mechanism --workers 5
.venv/Scripts/python.exe -m embodied.mechanism results/mechanism --report-only
```

## Amendment after the run, before outcomes were read

All 480 runs completed with the frozen files unchanged. The report step then stopped because the integrity check required the `updates` arm to make exactly 2,133 updates. In 7 of 80 seeds it made 2,134, since a scheduled update can land just after a catch-up. The check now allows one extra update. No run was repeated, removed or changed. The [original protocol](results/mechanism/frozen/MECHANISM.md) and [original code](results/mechanism/frozen/mechanism.py.txt) match the hashes in the [manifest](results/mechanism/manifest.json).
