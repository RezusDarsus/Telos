# Embodied Robot Lab

This is a simulation-only upgrade from the original grid benchmark. The earlier millions of episodes remain evidence about the grid model. The new experiments test continuous navigation, held-out wheel dynamics, primitive-based option discovery, and learning across a robot's lifetime.

![Warehouse return and synchronized robot state](research/screens/warehouse.png)

## Run and watch

The recorded Windows environment uses Python 3.14, Gymnasium 1.3.0, MuJoCo 3.8.0 and PyTorch 2.14.0. The pilot used CPU training with one Torch thread per worker. Use an isolated environment when starting from a clean copy.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r embodied/requirements.txt
.venv/Scripts/python.exe -m unittest embodied.test_simulation
.venv/Scripts/python.exe -m embodied studio results/embodied-replication
```

Choose a saved policy and one of its recorded lifetime episodes. Use Space to play or pause, the arrow keys to step and the slider to scrub. **Run final policy** always loads `final.pt`, including while an earlier recording is on screen. It evaluates that frozen controller on a chosen family and seed. The replay displays the lidar field of view, obstacles, moving actors, active primitive, option, speed, battery, floor and contact count.

```powershell
.venv/Scripts/python.exe -m embodied studio results/mujoco-replication
.venv/Scripts/python.exe -m embodied studio results/transfer-validation
```

The first command opens a top-down recording of the reactive baseline. The second lets you switch between the reactive controller and two trained policies on warehouse seed 91300000 from the [cross-engine evaluation](results/transfer-validation/REPORT.md). To inspect the original 3D scene in a passive viewer, use MuJoCo.

```powershell
.venv/Scripts/python.exe -m mujoco.viewer --mjcf results/mujoco-replication/warehouse.xml
```

## Environment and body

| Family | Distinct modeled challenge |
|---|---|
| Warehouse | Regular shelving aisles, crossing machinery and heavier payload |
| Hospital | Pedestrians with irregular motion, separated by broad doorways |
| University | Doorways and a populated central hall |
| Shopping mall | Higher crowd density and kiosks |
| Forest | Scattered trunks and inconsistent rolling resistance |
| Desert | High drag, low initial charge and a reachable charging pad |
| Snow and ice | Low grip, patch-specific slip and longer braking |
| Flood | Time-activated wet terrain and a newly blocked region |
| Disaster | Delayed collapse gates and moving debris |
| Maze | Alternating offset doorways and reduced sensing distance |
| Underground tunnels | Long narrow corridor, sensor noise and dropouts |
| Construction | Periodically impassable gates, movable machinery and a heavier payload |
| Multi-floor building | Two collision layers and a lift requiring a stationary dwell |
| Unknown planet | Lower gravity, reduced grip, sensor noise and mechanical wear |
| Multi-robot | Scripted peers that yield in close encounters |

A seeded world varies start and goal placements, actor motion and body parameters. Fast dynamics model acceleration, braking, yaw response, traction-dependent lateral slip, payload, wear, damage and energy expenditure. The mobile body can recharge on a pad while nearly stationary. Sensor observations include a finite field of view, range noise and recorded missing returns. Multi-floor travel uses a logical lift transition. The multi-robot family models yielding interaction with scripted peers. It remains a single learned policy. In the 3D layer, a free chassis, contacting tires and velocity-controlled wheel joints replace the fast kinematics. The 3D test covers five families. Battery behavior and the policy's ranging interface are shared approximations.

## Lifetime experiment

The training sequence is warehouse → hospital → forest → snow/ice → disaster → unknown planet. The robot then returns to the original frozen warehouse maps without receiving additional warehouse training. The nine families outside the curriculum are tested on separate maps after the final stage. Training, option selection, option validation, transfer checks, calibration and evaluation have separate deterministic seed ranges. Each checkpoint reports zero-shot, mid-stage and post-stage success or distance. The entire controller and optimizer, replay experience, options and mobility memory are retained during a continual run. The reset control reinitializes a learner at each transition. A primitive-only continual control retains the network and replay but leaves option slots disabled. The frozen-prior control retains the supplied estimate.

The robot starts with seven short motion commands. The system mines positively rewarded action windows from its own rollouts, proposes sequences and evolves combinations through crossover and mutation. It validates automatic proposals against the frozen primitive selector at matching states on separate maps, then optionally admits them into the library. It screens existing options again in a new environment and can temporarily block candidates that lose reward or add contacts on the transfer checks. This demonstrates discovery, admission and occasional execution of short action programs. The experiments have yet to establish that these programs improve lifelong learning or that the agent invents semantically named routines such as autonomous charging.

For example, one seed mined `forward → forward → arc right → forward → forward` from its warehouse experience. It admitted the sequence in the forest after a positive result on paired validation states. Another forest candidate came from crossover and mutation. Per-seed candidate records include the underlying action sequence, validation sample count, reward difference and whether it was admitted.

Calibration tests infer a normalized mobility property from measured acceleration under a controlled forward command. The recorded estimate moves away from intentionally inaccurate starting assumptions. An independent simulator assay supplies the error reference. This is correction of a numerical mobility assumption. Interpreting arbitrary human instructions is outside the evidence.

## Results

The pilot and replication completed **32 lifetimes and 5,088 training navigation episodes**. The audit loaded all saved policies and exactly reproduced **96 showcased trajectories**. These are descriptive results over three pilot seeds and five independent replication seeds per arm.

| Warehouse return success | Pilot | Fresh-seed replication |
|---|---:|---:|
| Continual learner with discovered options | 70.8% | 38.0% |
| Reset at every transition | 8.3% | 14.0% |
| Primitive-only continual learner | 70.8% | 52.0% |
| Continual learner with frozen priors | 70.8% | 38.0% |

In the replication, the continual agent scored **70.0% before training on the unknown planet**, compared with 0% for the fresh reset arm. All runs used the same curricula and frozen evaluation sets within a paired seed. The replication's warehouse return improvement for the continual learner over reset ranged from −20 to +60 points across seeds. The primitive-only control's stronger mean leaves the navigation value of early option discovery unproven.

The replication admitted ten options under continual learning, five containing distinct primitives. It also screened out six option-environment combinations. Average mobility estimation error fell from 1.10 to 0.15 on the independent calibration check. Correcting calibration error did not distinguish average warehouse return from the frozen-prior arm.

There were **200 closed-loop rollouts** across the two MuJoCo reports, counting one rollout per controller, scene and engine. Both reports use the same ten scene seeds, so the reactive baseline repeats across reports. On the replication's held-out 3D scenes, the five frozen continual policies averaged **58% success**, while the hand-written reactive baseline scored **70%**. This establishes partial transfer between the same representation on two simulators; the scenes and sample size limit broader claims. Contact counts measure control ticks containing contact.

- [Pilot](results/embodied-pilot/REPORT.md) · [Fresh-seed replication](results/embodied-replication/REPORT.md) · [Lifetime curves](results/embodied-replication/lifetime-curves.png)
- [3D physics pilot](results/mujoco-validation/REPORT.md) · [3D physics replication](results/mujoco-replication/REPORT.md) · [Actual MuJoCo render](results/mujoco-replication/mujoco-preview.png)

## Follow-up studies

- [Frozen policy intervention](FOLLOWUP.md) compares one trained policy with and without access to its motion sequences on identical maps. [Results and raw episode records](results/followup/REPORT.md).
- [Matched interaction study](MATCHED.md) allocates the same simulator step budget to a learner that searches for sequences and one that uses primitives alone.
- [Cross-engine evaluation](results/transfer-validation/REPORT.md) compares 11 controllers on the same 25 scenarios in both simulators. [Separate outcome differences from overall rates](research/figures/README.md).

## Optional simulator interfaces

The [Webots project](results/webots-project/worlds/warehouse.wbt) exports a static warehouse, a differential-drive chassis and a self-contained reactive controller. The Webots installer was blocked by automatic execution review on this host, so the project remains unverified in Webots. MuJoCo provided the executed 3D validation.

The ROS bridge converts recorded trajectories to odometry, battery and laser records. A native ROS 2 Lyrical subscriber received all 30 messages on each of the three topics during a local replay test under `/embodied_sim`. [Native ROS 2 test](results/embodied-pilot/ros-runtime.json) · [Telemetry export](results/embodied-pilot/ros-telemetry.jsonl)

```powershell
.venv/Scripts/python.exe -m embodied.ros_bridge results/embodied-pilot/lifelong_s00/replays.json --jsonl results/embodied-pilot/ros-telemetry.jsonl
```

To publish under the local ROS 2 installation from this workspace:

```powershell
$env:PYTHONPATH = (Get-Location).Path
$env:EMBODIED_REPLAY = (Resolve-Path results/embodied-pilot/lifelong_s00/replays.json).Path
$env:ROS_AUTOMATIC_DISCOVERY_RANGE = "LOCALHOST"
$rosRoot = Join-Path $env:LOCALAPPDATA "ros2-lab"
Push-Location (Join-Path $rosRoot "ros2-windows")
& (Join-Path $rosRoot "pixi-bin/pixi.exe") run cmd.exe /d /c 'call local_setup.bat && python -m embodied.ros_bridge "%EMBODIED_REPLAY%"'
Pop-Location
```

Gemini Robotics ER 2 has an optional sandboxed proposal command. It requests a bounded action sequence and evaluates it against the frozen primitive controller on independent simulation states. The live command requires a Gemini API key. Live Gemini results are unavailable.

```powershell
.venv/Scripts/python.exe -m embodied.reasoning results/embodied-replication/lifelong_s22/final.pt forest results/gemini-option.json
```

## Reproduce the studies

```powershell
.venv/Scripts/python.exe -m embodied train results/new-embodied-pilot --seeds 3 --training 24 --testing 8 --workers 6
.venv/Scripts/python.exe -m embodied train results/new-embodied-replication --seeds 5 --seed-start 20 --training 28 --testing 10 --workers 8
.venv/Scripts/python.exe -m embodied report results/new-embodied-replication
.venv/Scripts/python.exe -m embodied physics results/new-mujoco-replication --campaign results/new-embodied-replication
```

[Gymnasium environment API](https://gymnasium.farama.org/v1.3.0/api/env/) · [MuJoCo Python API](https://mujoco.readthedocs.io/en/3.8.0/python.html) · [Webots controller API](https://cyberbotics.com/doc/guide/controller-programming) · [ROS 2 Windows support](https://github.com/ros2/ros2_documentation/blob/rolling/source/Get-Started/Installation/Windows-Install-Binary.rst) · [Gemini Robotics ER model card](https://deepmind.google/models/model-cards/gemini-robotics-er-2/)
