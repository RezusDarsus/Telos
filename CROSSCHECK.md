# Does the final result survive different physics? · MuJoCo protocol

Written while the [final study](FINAL.md) was still training and before any of its outcomes were read. MuJoCo is a second simulator, not a robot. No result here is evidence about hardware.

## Question

Do the final study's four primary contrasts keep their direction and size when the same frozen policies drive a robot with wheel, contact and friction dynamics?

## Design

Every final checkpoint is tested: 400 training seeds, three arms and two step budgets, 2,400 policies in all. The hand-written reactive controller runs beside them. Nothing is retrained or selected.

Each training seed gets 50 new warehouse maps from the `family-test` split, which no earlier step of these seeds has used. All seven controllers for a seed run on the same maps in both the training simulator and MuJoCo. Policies are greedy and keep the mobility hint they calibrated in the training simulator. The two engines share map generation, range sensing, the goal bearing and the battery rules, so agreement says nothing about sensing errors.

## Analysis

The training seed is the unit of analysis and arms are paired by seed. The four contrasts match the final study: `reuse` minus `primitive` and `reuse` minus `unused`, each at 1× and 3× steps. For each one, report:

- the difference in each engine, with a 95% interval and a Bonferroni-adjusted 98.75% interval in MuJoCo, using the final protocol's bootstrap and its definitions of resolved and small;
- the change between engines, MuJoCo minus training simulator, with an unadjusted 95% interval.

A contrast **carries over** if its MuJoCo reading is the same as its reading on these maps in the training simulator and the two estimates have the same sign. Otherwise it does not, and the report says so.

Descriptive results are success and contacts in each engine, the reactive controller, and the share of controller and map pairs where only one engine reached the goal.

There is no interim analysis or early stopping. The run starts only after the final study's own checks have passed. Development seed 96 is excluded.

## Run

```powershell
.venv/Scripts/python.exe -m embodied.crosscheck results/crosscheck-dev --development
.venv/Scripts/python.exe -m embodied.crosscheck results/crosscheck --workers 5
.venv/Scripts/python.exe -m embodied.crosscheck results/crosscheck --report-only
```
