"""Check the G1 MID-360 on the S100 after sourcing ~/g1/ros-env.sh."""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, PointCloud2
from sensor_msgs_py import point_cloud2


def enable_driver():
    sdk_python = Path.home() / "g1" / "g1-python"
    script = """
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.robot_state.robot_state_client import RobotStateClient
ChannelFactoryInitialize(0, 'eth0')
client = RobotStateClient()
client.SetTimeout(3)
client.Init()
code, services = client.ServiceList()
if code != 0:
    raise SystemExit(f'ServiceList failed: {code}')
driver = next((s for s in services if s.name == 'lidar_driver'), None)
if driver is None or driver.status not in (0, 1):
    raise SystemExit('Unknown lidar_driver service state')
if driver.status == 1:
    code = client.ServiceSwitch('lidar_driver', True)
    if code != 0:
        raise SystemExit(f'lidar_driver start failed: {code}')
"""
    subprocess.run([str(sdk_python), "-c", script], check=True, timeout=12)


def summarize_cloud(msg):
    points = point_cloud2.read_points(msg, field_names=["x", "y", "z"])
    xyz = np.column_stack([points[k] for k in ("x", "y", "z")])
    usable = np.isfinite(xyz).all(axis=1) & (xyz != 0).any(axis=1)
    if usable.any():
        return {
            "frame": msg.header.frame_id, "total": int(xyz.shape[0]),
            "usable": int(usable.sum()), "first_xyz": xyz[usable][0].tolist(),
        }
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--enable-driver", action="store_true",
                        help="Start the stock lidar_driver service if stopped")
    args = parser.parse_args()
    if args.enable_driver:
        enable_driver()
    rclpy.init()
    node = rclpy.create_node("g1_mid360_check")
    measurements = {}

    def cloud(msg):
        if "points" in measurements:
            return
        summary = summarize_cloud(msg)
        if summary:
            measurements["points"] = summary

    def imu(msg):
        vector = msg.angular_velocity
        values = [vector.x, vector.y, vector.z]
        if np.isfinite(values).all():
            measurements["gyro_xyz"] = values

    try:
        node.create_subscription(PointCloud2, "/utlidar/cloud_livox_mid360",
                                 cloud, qos_profile_sensor_data)
        node.create_subscription(Imu, "/utlidar/imu_livox_mid360",
                                 imu, qos_profile_sensor_data)
        deadline = time.monotonic() + 8
        while len(measurements) < 2 and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.2)
        print(json.dumps(measurements))
        return 0 if len(measurements) == 2 else 1
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
