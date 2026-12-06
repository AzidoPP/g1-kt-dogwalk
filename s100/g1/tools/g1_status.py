import argparse
import json
import math
import subprocess
import sys

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_


def main():
    parser = argparse.ArgumentParser(description="Read one G1 LowState DDS sample.")
    parser.add_argument("--interface", default="eth0")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=8)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive number of seconds")
    if args.domain < 0:
        parser.error("--domain must be non-negative")

    result = subprocess.run(
        ["ip", "-j", "-4", "address", "show", "dev", args.interface],
        capture_output=True,
        text=True,
    )
    interfaces = json.loads(result.stdout) if result.returncode == 0 else []
    if not interfaces:
        print(f"Interface {args.interface} was not found.", file=sys.stderr)
        return 2
    interface = interfaces[0]
    if "LOWER_UP" not in interface["flags"] or not interface["addr_info"]:
        print(f"Interface {args.interface} needs a link and an IPv4 address.", file=sys.stderr)
        return 2

    ChannelFactoryInitialize(args.domain, args.interface)
    subscriber = ChannelSubscriber("rt/lowstate", LowState_)
    subscriber.Init()
    try:
        sample = subscriber.Read(args.timeout)
    finally:
        subscriber.Close()
    if sample is None:
        print(f"No G1 LowState arrived on {args.interface} within {args.timeout:g} s.", file=sys.stderr)
        return 1

    def finite(value):
        return value if math.isfinite(value) else None

    imu = sample.imu_state
    print(json.dumps({
        "interface": args.interface,
        "domain": args.domain,
        "tick": sample.tick,
        "mode_machine": sample.mode_machine,
        "mode_pr": sample.mode_pr,
        "imu_rpy": [finite(value) for value in imu.rpy],
        "imu_gyroscope": [finite(value) for value in imu.gyroscope],
        "imu_accelerometer": [finite(value) for value in imu.accelerometer],
        "motor_slots": len(sample.motor_state),
        "joint_position": [finite(motor.q) for motor in sample.motor_state],
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
