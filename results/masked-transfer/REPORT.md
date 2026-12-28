# Is it the skills or the network? · exploratory follow-up

Added after the [cross-check](../crosscheck/REPORT.md) was read, so these contrasts were not planned. The same 400 `reuse` policies per budget run with skills on or off, on the same maps. Differences are in percentage points with unadjusted 95% seed bootstraps. Simulation only.

| Steps | Engine | Skills on | Skills off | On − off, same weights | Skills off − primitive learner |
|---|---|---:|---:|---:|---:|
| 1× | Training simulator | 41.6% | 39.4% | +2.2 (+1.2 to +3.3) | -3.5 (-5.9 to -1.1) |
| 1× | MuJoCo | 46.6% | 49.1% | -2.5 (-3.6 to -1.3) | -4.2 (-6.8 to -1.6) |
| 3× | Training simulator | 51.8% | 50.4% | +1.4 (+0.5 to +2.3) | -1.6 (-3.4 to +0.2) |
| 3× | MuJoCo | 60.9% | 63.8% | -2.9 (-3.9 to -1.9) | -3.1 (-5.0 to -1.1) |

[Seed table](seeds.csv) · [Contrasts](contrasts.json) · [Manifest](manifest.json)
