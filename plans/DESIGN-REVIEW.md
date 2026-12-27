# Replay design review

## Desktop implementation

The four 1280 × 720 screenshots show a common replay layout. The desktop layout checks also covered 1920 × 1080 and 100% and 125% Tk scaling. These observations come from a review of the captures. An independent timed human review remains open.

| Screen | What a reviewer can tell | Remaining ambiguity |
|---|---|---|
| [Warehouse return](../research/screens/warehouse.png) | Policy `lifelong_s20` is paused at step 30 of 46, 4.55 m from the goal. The footer confirms eventual success. | The source note explains selection, but the 38% return rate is only available in the [paired results](../research/figures/README.md) and standalone preview. Keep that context alongside the screenshot. |
| [Grid navigation](../research/screens/grid.png) | The highest-utility unseen run is labeled as a showcase. The 100% chart value measures belief accuracy. | “Outcome · In progress” and “Final result · Goal reached” refer to different points in time. “Current step” would separate the first reading from the final result more clearly. |
| [Reactive MuJoCo replay](../research/screens/mujoco.png) | The header names the reactive baseline and the recorded top-down view. The missing lidar reading is explicit. | The label “Skill · None” means no sequence is active. It does not by itself identify the controller. Keep the header visible in crops. |
| [Transfer comparison](../research/screens/transfer.png) | The controller selector and seed identify the recorded scenario. | The historical trail crosses a moving obstacle's current position despite zero contacts. The map combines past robot positions and current obstacle positions. Use the contact count to assess collisions. |

## Standalone concept

The [interactive preview](replay.html) opens at step 30 of the [warehouse return recording](../results/embodied-replication/lifelong_s20/replays.json). It shows a chosen success from the continuous simulator. The [checkpoint table](../results/embodied-replication/checkpoints.csv) gives the broader outcome. The five lifelong policies reached the goal on 6, 1, 5, 4 and 3 of their ten return trials respectively. The preview now shows this context beside the map.

## What changed

- Moved the slider onto its own row below 440 px and reduced vertical spacing on short desktop screens to keep playback controls within reach.
- Added the step and remaining distance to the slider's accessible value. Suppressed repeated live announcements from changing telemetry. Held Space no longer toggles playback repeatedly, and modified arrow keys are left to the browser.
- Disabled lidar when no usable readings exist. Missing rays are skipped. The trace now labels its full-episode time range, and the end marker stays within the plot.

## Verification

A Node VM check compared every embedded field across all 47 frames with the original JSON, using the final seven sensor values for lidar. All matched. The check exercised playback restart, stopping after step 46, stepping, scrubbing, lidar visibility, arrow keys, Space, and a missing sensor array. No invalid coordinates were produced. Step 30 shows 4.55 m remaining and step 46 shows 0.60 m.

Browser startup timed out. The checks above used simulated DOM elements and timers. Visual inspection at 1440 and 390 px, Windows scaling at 125%, and testing with a screen reader remain open.

## Regression cases for the desktop viewers

| Case | Fixture | Expected behavior |
|---|---|---|
| Goal missed | [reset_s20](../results/embodied-replication/reset_s20/replays.json), warehouse return, seed 30170005, 141 frames | Stop at step 140 and indicate the missed goal. This reset policy and seed differ from the selected success. |
| Missing lidar | [Recorded reactive MuJoCo baseline](../results/mujoco-replication/replay.json), 41 frames | Draw the map without rays. Disable the overlay and restore it when switching back to a sensor-equipped recording. |
| Floor change | Use the multi-floor world from [worlds.py](../embodied/worlds.py) and capture states immediately before and after the lift dwell. | Show the active floor, separate floor trails and distinguish a goal on the other floor. Reverse stepping should restore the prior floor. |

The first two recordings were checked for identity and frame count. The [desktop test](../tests/test_embodied_studio.py#L68) changes a frame's floor and checks that the trail does not bridge the transition. A full lift-dwell replay remains a separate manual test. The HTML preview contains one episode.
