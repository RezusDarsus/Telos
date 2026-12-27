# Warehouse return · film notes

[Watch the silent 90-second demonstration](demo.mp4). The film renders recorded simulator states and a deterministic replay of the same trained policy. The movement is slowed to make individual decisions visible. No robot hardware was involved.

| Time | What to look for |
|---|---|
| 00:00 | The robot revisits the warehouse after training in five other environments. |
| 00:07 | Its learned sequence consists of two forward commands, an arc right and two more forward commands. |
| 00:15 | On map 30170004 the robot reaches the target in 46 steps without contact. This is the original showcase selected for high reward. |
| 00:36 | Map 30170003 is the first unsuccessful warehouse return in the same evaluation set. The robot stalls, moves again and reaches the 12-contact limit at step 51. |
| 00:57 | The frozen policy succeeds on six of ten warehouse maps. |
| 01:07 | Across five paired training seeds, the difference against continual learning with individual actions ranges from −40 to +20 percentage points. |
| 01:14 | On 500 new paired scenarios across five original frozen policies, the success rate was 50.0% with sequences enabled and 49.6% with sequences disabled. |
| 01:22 | In 46 new training pairs, allocating the same number of simulator steps to each learner yielded 21.5% success with discovery and 37.6% with individual actions only. |

The two replays illustrate variation across maps. Each row of the comparison represents separately trained policies. The [frozen-policy follow-up](../results/followup/REPORT.md) tests what changes when the same policy loses access to its sequences. The [matched training comparison](../MATCHED.md) tests a different intervention. Discovery consumes some of the 10,800 simulator steps, so the two learners receive different amounts of navigation practice.

## Rebuild

From the project root, start with the [continuous simulator environment](../EMBODIED.md), then run the following commands. The renderer looks for Segoe UI and Consolas or DejaVu Sans and Mono.

```powershell
.venv/Scripts/python.exe -m pip install Pillow imageio-ffmpeg
.venv/Scripts/python.exe -m research.demo
```

The [renderer](demo.py) checks the outcomes against [the ten recorded evaluations](../results/embodied-replication/lifelong_s20/evaluation.json), loads [the successful trace](../results/embodied-replication/lifelong_s20/replays.json), and reconstructs the failure with the saved final policy and warehouse mobility estimate. It reads [checkpoint measurements](../results/embodied-replication/checkpoints.csv) for the original paired comparisons. The final two charts read [frozen-policy seed results](../results/followup/seeds.csv) and [matched training seed results](../results/matched-training/seeds.csv). The output is 2,160 frames of silent H.264 video at 1280 × 720 and 24 fps.
