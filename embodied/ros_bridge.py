"""Publish recorded simulator telemetry on a ROS 2 simulation namespace."""

import argparse
import json
from math import cos, sin
from pathlib import Path

from .worlds import CONTROL_INTERVAL as STEP_TIME, LIDAR_ANGLES as RAYS, build_world


def telemetry(raw, world):
    yaw = raw["yaw"]
    ranges = [None if value < 0 else value * world.sensor_range for value in raw["sensors"][-len(RAYS):]]
    return {"time": raw["steps"] * STEP_TIME, "x": raw["x"], "y": raw["y"], "yaw": yaw,
            "qz": sin(yaw / 2), "qw": cos(yaw / 2), "speed": raw["speed"],
            "battery": raw["battery"], "range_max": world.sensor_range, "ranges": ranges,
            "floor": raw["floor"], "skill": raw["skill"]}


def replay(path: Path, index: int):
    scenarios = json.loads(path.read_text(encoding="utf-8"))
    scenario = scenarios[index]
    world = build_world(scenario["family"], scenario["scenario_seed"])
    return [telemetry(frame, world) for frame in scenario["frames"]]


def publish(records):
    try:
        import rclpy
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import BatteryState, LaserScan
    except ImportError as error:
        raise SystemExit("Source a ROS 2 Python environment to publish. --jsonl checks conversion without ROS 2.") from error

    rclpy.init()
    node = rclpy.create_node("embodied_replay", namespace="/embodied_sim")
    odom = node.create_publisher(Odometry, "odom", 10)
    health = node.create_publisher(BatteryState, "battery", 10)
    laser = node.create_publisher(LaserScan, "scan", 10)
    pending = iter(records)

    def send():
        data = next(pending, None)
        if data is None:
            timer.cancel()
            rclpy.shutdown()
            return
        stamp = node.get_clock().now().to_msg()
        pose = Odometry()
        pose.header.stamp, pose.header.frame_id = stamp, "sim_odom"
        pose.child_frame_id = "sim_base_link"
        pose.pose.pose.position.x, pose.pose.pose.position.y = data["x"], data["y"]
        pose.pose.pose.orientation.z, pose.pose.pose.orientation.w = data["qz"], data["qw"]
        pose.twist.twist.linear.x = data["speed"]
        odom.publish(pose)
        battery = BatteryState()
        battery.header.stamp, battery.header.frame_id = stamp, "sim_base_link"
        battery.percentage, battery.present = data["battery"], True
        health.publish(battery)
        scan = LaserScan()
        scan.header.stamp, scan.header.frame_id = stamp, "sim_lidar"
        scan.angle_min, scan.angle_max = RAYS[0], RAYS[-1]
        scan.angle_increment = (RAYS[-1] - RAYS[0]) / (len(RAYS) - 1)
        scan.scan_time, scan.range_min, scan.range_max = STEP_TIME, 0.0, data["range_max"]
        scan.ranges = [value if value is not None else float("nan") for value in data["ranges"]]
        laser.publish(scan)

    timer = node.create_timer(STEP_TIME, send)
    try:
        from rclpy.executors import ExternalShutdownException
        try:
            rclpy.spin(node)
        except ExternalShutdownException:
            pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--jsonl", type=Path)
    args = parser.parse_args()
    rows = replay(args.replay, args.index)
    if args.jsonl:
        args.jsonl.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        print(f"Converted {len(rows)} frames to odometry, battery and scan records.")
    else:
        publish(rows)
