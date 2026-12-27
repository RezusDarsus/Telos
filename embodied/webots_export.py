"""Generate a standalone Webots differential-drive warehouse project."""

import argparse
import json
from pathlib import Path

from .worlds import HEIGHT, WIDTH, build_world

CONTROLLER = '''from controller import Supervisor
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
'''


def solid(center, size, color="0.21 0.34 0.47"):
    pos = " ".join(str(item) for item in center)
    dims = " ".join(str(item) for item in size)
    return (f'Solid {{ translation {pos} children [ Shape {{ appearance PBRAppearance {{ '
            f'baseColor {color} roughness 0.80 }} geometry Box {{ size {dims} }} }} ] '
            f'boundingObject Box {{ size {dims} }} }}')


def wheel(y, side):
    return f"""HingeJoint {{
    jointParameters HingeJointParameters {{ axis 0 1 0 anchor 0 {y} -0.043 }}
    device [ RotationalMotor {{ name "{side} wheel" maxVelocity 20 maxTorque 3.2 }} ]
    endPoint Solid {{
      translation 0 {y} -0.043
      children [ Shape {{ appearance PBRAppearance {{ baseColor 0.08 0.09 0.13 roughness .82 }}
        geometry Cylinder {{ radius .15 height .072 }} }} ]
      boundingObject Cylinder {{ radius .15 height .072 }}
      physics Physics {{ density -1 mass .32 }}
    }}
  }}"""


def export(directory: Path, seed: int, batch=False):
    directory.mkdir(parents=True, exist_ok=False)
    world = build_world("warehouse", seed)
    worlds = directory / "worlds"
    worlds.mkdir()
    controller = directory / "controllers" / "lab_robot"
    controller.mkdir(parents=True)
    (controller / "lab_robot.py").write_text(CONTROLLER, encoding="utf-8")
    objects = [solid((WIDTH/2, HEIGHT/2, -.07), (WIDTH, HEIGHT, .14), "0.84 0.89 0.95")]
    walls = list(world.walls[0]) + [(0, -.12, WIDTH, 0), (0, HEIGHT, WIDTH, HEIGHT+.12),
                                   (-.12, 0, 0, HEIGHT), (WIDTH, 0, WIDTH+.12, HEIGHT)]
    for x0, y0, x1, y1 in walls:
        objects.append(solid(((x0+x1)/2, (y0+y1)/2, .55), (x1-x0, y1-y0, 1.10)))
    x, y = world.start
    gx, gy = world.goal
    text = f"""#VRML_SIM R2027a utf8
WorldInfo {{ basicTimeStep 16 coordinateSystem "ENU" }}
Viewpoint {{ orientation 1 0 0 .55 position 7 -4 16 }}
Background {{ skyColor [ 0.86 0.92 0.99 ] }}
DirectionalLight {{ ambientIntensity .7 direction -.2 -.1 -1 }}
{chr(10).join(objects)}
Transform {{ translation {gx} {gy} .009 children [
  Shape {{ appearance PBRAppearance {{ baseColor .16 .7 .39 }} geometry Box {{ size 1.1 1.1 .018 }} }} ] }}
Robot {{
  translation {x} {y} .194
  children [
    Shape {{ appearance PBRAppearance {{ baseColor .13 .42 .82 roughness .65 }}
      geometry Box {{ size .5 .405 .15 }} }}
    Lidar {{ name "front lidar" translation 0.23 0 .11 horizontalResolution 25
      fieldOfView 2.56 numberOfLayers 1 minRange .1 maxRange 5.2 }}
    {wheel(.232, "left")}
    {wheel(-.232, "right")}
  ]
  name "research robot"
  controller "lab_robot"
  supervisor TRUE
  customData "{'batch' if batch else ''}"
  boundingObject Group {{ children [
    Box {{ size .50 .405 .15 }}
    Transform {{ translation .244 0 -.155 children [ Sphere {{ radius .038 }} ] }}
    Transform {{ translation -.244 0 -.155 children [ Sphere {{ radius .038 }} ] }}
  ] }}
  physics Physics {{ density -1 mass 3.8 }}
}}
"""
    (worlds / "warehouse.wbt").write_text(text, encoding="utf-8")
    (directory / "scenario.json").write_text(json.dumps({"seed": seed, "goal": world.goal}, indent=2), encoding="utf-8")
    print(worlds / "warehouse.wbt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=90071)
    parser.add_argument("--batch", action="store_true")
    arguments = parser.parse_args()
    export(arguments.output, arguments.seed, arguments.batch)
