from controller import Supervisor
import json
from math import atan2, hypot, pi
from pathlib import Path

robot = Supervisor()
dt = int(robot.getBasicTimeStep())
left = robot.getDevice("left wheel")
right = robot.getDevice("right wheel")
lidar = robot.getDevice("front lidar")
lidar.enable(dt)
for motor in (left, right):
    motor.setPosition(float("inf"))
    motor.setVelocity(0)
project = Path(__file__).resolve().parents[2]
scenario = json.loads((project / "scenario.json").read_text())
goal = scenario["goal"]
frames = []
body = robot.getSelf()
for tick in range(1200):
    if robot.step(dt) == -1:
        break
    x, y, _ = body.getPosition()
    rotation = body.getOrientation()
    yaw = atan2(rotation[3], rotation[0])
    relative = (atan2(goal[1] - y, goal[0] - x) - yaw + pi) % (2*pi) - pi
    goal_distance = hypot(goal[0] - x, goal[1] - y)
    sensors = lidar.getRangeImage()
    clearance = min(sensors[10:15], default=5)
    if clearance < 0.95:
        turn = 0.6 if sum(min(5, ray) for ray in sensors[:7]) > sum(min(5, ray) for ray in sensors[-7:]) else -0.6
        throttle = 0.0
    else:
        turn = max(-1, min(relative, 1))
        throttle = 0.75 * max(0.0, 1.0 - abs(relative))
    left.setVelocity(12 * throttle - 4.5 * turn)
    right.setVelocity(12 * throttle + 4.5 * turn)
    frames.append({"x": x, "y": y, "yaw": yaw, "time": robot.getTime(), "goal_distance": goal_distance})
    if goal_distance < 0.67:
        break
for motor in (left, right):
    motor.setVelocity(0)
record = {"success": bool(frames and frames[-1]["goal_distance"] < .67), "frames": frames}
(project / "webots-rollout.json").write_text(json.dumps(record, indent=2))
print(f"Webots recorded {len(frames)} physics steps, success={record['success']}.")
if "batch" in robot.getCustomData():
    robot.simulationQuit(0)
