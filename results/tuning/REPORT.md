# Tuning update levels and step budgets

30 tuning seeds, 50 warehouse return maps each. Simulation only. This run chooses settings; the final study tests them on fresh seeds. Intervals are unadjusted 95% seed bootstraps.

| Steps | Updates | primitive | reuse | Mean of both | reuse − primitive | Chosen |
|---|---:|---:|---:|---:|---:|---|
| 1× | 1× (2,133) | 36.6% (31.9 to 41.1) | 40.9% (34.7 to 47.2) | 38.8% | +4.3 (-3.3 to +12.3) |  |
| 1× | 2× (4,266) | 40.1% (34.6 to 45.5) | 44.8% (40.4 to 48.9) | 42.5% | +4.7 (-1.7 to +10.9) | Yes |
| 1× | 4× (8,532) | 34.8% (27.9 to 41.6) | 30.7% (25.2 to 36.2) | 32.8% | -4.1 (-12.6 to +5.1) |  |
| 1× | 8× (17,064) | 22.2% (16.7 to 28.1) | 19.5% (13.9 to 25.3) | 20.9% | -2.7 (-11.9 to +6.4) |  |
| 3× | 1× (6,453) | 47.7% (43.7 to 51.6) | 51.3% (46.3 to 55.5) | 49.5% | +3.6 (-1.9 to +8.6) | Yes |
| 3× | 2× (12,906) | 47.7% (42.1 to 53.3) | 47.8% (43.6 to 51.9) | 47.7% | +0.1 (-6.3 to +6.3) |  |
| 3× | 4× (25,812) | 44.2% (39.9 to 48.5) | 49.1% (44.1 to 53.8) | 46.7% | +4.9 (-0.7 to +10.9) |  |
| 3× | 8× (51,624) | 35.4% (29.5 to 41.1) | 38.1% (32.4 to 43.9) | 36.8% | +2.7 (-4.2 to +9.6) |  |

The hand-written controller reached 58.0% (55.5 to 60.4) on the same maps.

- At 1× steps, the shared choice is 2× updates. Alone, primitive did best at 2× and reuse at 2×.
- At 3× steps, the shared choice is 1× updates. Alone, primitive did best at 1× and reuse at 1×.

[Protocol](../../TUNING.md) · [Seed table](seeds.csv) · [Choice](choice.json) · [Manifest](manifest.json)
