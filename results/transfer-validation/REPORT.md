# Do the same controllers succeed on the same maps in both simulators?

We froze ten final checkpoints from the [continuous replication](../embodied-replication/REPORT.md) and added the hand-coded reactive controller. Each ran on the same 25 new worlds in both engines (550 closed-loop episodes). Each family contributed five worlds. The [protocol](protocol.json), including the seed list and checkpoint checksums, was written before evaluation.

## Success by engine

Each pair uses the same controller and scenario. Disagreement counts pairs where only one engine reached the goal, even when gains and losses cancel in the average.

| Controller | Pairs | Fast | MuJoCo | Fast only | MuJoCo only | Disagreement |
|---|---:|---:|---:|---:|---:|---:|
| Continual with options | 125 | 50.4% | 68.8% | 10 | 33 | 34.4% |
| Continual without options | 125 | 49.6% | 66.4% | 5 | 26 | 24.8% |
| Reactive | 25 | 76.0% | 88.0% | 0 | 3 | 12.0% |

## MuJoCo by paired training seed

| Training seed | With options | Without options | Difference (percentage points) |
|---|---:|---:|---:|
| 20 | 84% | 76% | +8.0 |
| 21 | 60% | 64% | -4.0 |
| 22 | 68% | 84% | -16.0 |
| 23 | 56% | 20% | +36.0 |
| 24 | 76% | 88% | -12.0 |

Mean difference was +2.4 percentage points across five training seed pairs, ranging from -16.0 to +36.0. Both learning and action availability differ between these regimes. This comparison cannot isolate the effect of invoking a learned option.

## Contacts and option use

| Controller | Fast contacts | MuJoCo contacts | Fast calls | MuJoCo calls |
|---|---:|---:|---:|---:|
| Continual with options | 4.33 | 2.95 | 5.78 | 5.81 |
| Continual without options | 3.92 | 3.34 | 0.00 | 0.00 |
| Reactive | 2.60 | 1.52 | 0.00 | 0.00 |

Counts are means per episode. Each engine counts control intervals with detected obstacle contact under its own dynamics. The engines share a ranging interface and the same default mobility estimate (0.75), independent of remembered calibration.

These are descriptive simulation results on 25 shared maps. The 125 pairs per learned regime reuse five policies, and the reactive baseline has one controller. This test adds fresh worlds without adding independent training seeds or hardware evidence.

## Reproduction

Run `python -m embodied.validate_transfer results/new-transfer` from the project root with the replication checkpoints present. To regenerate only the tables, run `python -m embodied.validate_transfer results/transfer-validation --report-only`.

[Episode data](episodes.csv) · [Paired summaries](summary.json) · [MuJoCo warehouse traces for the reactive controller](reactive-warehouse.json), [lifelong_s20](lifelong_s20-warehouse.json) and [primitive_s20](primitive_s20-warehouse.json).
