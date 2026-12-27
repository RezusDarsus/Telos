# Warehouse return with frozen policies

## Protocol set before the follow-up run

The [continuous replication](results/embodied-replication/REPORT.md) found lower mean warehouse return success in the lifelong agent with options than in its primitive-only control. This follow-up asks a narrower question. What changes when the *same* trained policy loses access to its options at deployment?

Use every final lifelong and primitive checkpoint from training seeds 20–24. Freeze network weights, blocked options, eligibility rules and the stored warehouse mobility hint. Run greedy evaluation in the fast continuous simulator with exploration and training disabled. No tuning, candidate selection or model ranking on these maps.

For each training seed `s`, use 100 warehouse scenarios with IDs `120000000 + 1000*s + i`, where `i` ranges from 0 to 99. This range is outside the pilot, replication and MuJoCo validation splits. Each scenario is shared across all three conditions within one training seed.

1. **Enabled** runs the deployed lifelong controller, respecting its saved transfer blocks.
2. **Masked** runs the identical controller with only primitive actions available.
3. **Primitive** runs the independently trained primitive-only continual controller from the same training seed.

**Primary outcome** is the within-seed difference in warehouse success rates, enabled minus masked. The secondary comparison subtracts primitive from enabled. Report both in percentage points, averaging the five seed differences equally. Report contacts, option calls and discordant successes as diagnostics. Reproduce each saved controller's original ten warehouse outcomes first and stop on any mismatch.

Use the full distribution of all 3,125 ordered bootstrap draws of five training seeds with replacement. Report descriptive 2.5th and 97.5th percentiles using the nearest-rank convention. Five independent training pairs make uncertainty estimates fragile. The additional maps refine estimates for these policies and do not constitute new training replicates. Report every paired estimate. A deployment mask can disrupt a policy trained to rely on options, so the primary contrast cannot measure their contribution during training.

## Reproduction

```powershell
.venv/Scripts/python.exe -m embodied.followup results/new-followup
```

Use a fresh destination. The source checkpoints are in `results/embodied-replication`. See the [recorded outputs](results/followup/REPORT.md).

The [delivered manifest](results/followup/manifest.json) records a retrospective SHA-256 check. After evaluation, all ten checkpoint files matched the names and digests in the [transfer protocol](results/transfer-validation/protocol.json). The original follow-up did not log hashes at load time. New runs compare digests before and after evaluation and stop if any checkpoint changed.

## What changed on the new maps

Across 500 paired scenarios the enabled controller completed 250 and the masked controller completed 248. This small net difference hides 160 changed outcomes. With training seed 21, access to options reduced success by 23 points. With seed 22 it increased success by 14 points. Seed 23 called no options, and its enabled and masked runs agreed on every outcome. The five pairs do not establish that the average effect is negligible.

One example from [seed 20's discovery log](results/embodied-replication/lifelong_s20/summary.json) illustrates why an option might never enter the library. At warehouse training episode 14, three forward commands beat the primitive baseline by 0.099 reward on average and produced one fewer contact in total. They exceeded the per-trial reward threshold on only 3 of 12 validation trials. The [admission rule](embodied/learning.py#L215) required at least 4 wins, so the candidate was rejected.

The [separate matched-training study](MATCHED.md) uses new training seeds and ten paired warehouse maps per seed to test the effect of allocating a fixed interaction budget to skill discovery.
