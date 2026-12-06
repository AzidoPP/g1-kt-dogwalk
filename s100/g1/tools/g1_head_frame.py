"""Read one JPEG from the factory G1 video service."""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.video.video_client import VideoClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination JPEG path")
    parser.add_argument("--interface", default="eth0")
    parser.add_argument("--timeout", type=float, default=4.0)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive number of seconds")

    ChannelFactoryInitialize(0, args.interface)
    client = VideoClient()
    client.SetTimeout(args.timeout)
    client.Init()
    code, sample = client.GetImageSample()
    if code != 0 or not sample:
        raise SystemExit(f"G1 video service returned code {code} without a JPEG")

    jpeg = bytes(sample)
    if not jpeg.startswith(b"\xff\xd8"):
        raise SystemExit("G1 returned data without a JPEG header")
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit("Could not decode the G1 JPEG")

    args.output.write_bytes(jpeg)
    height, width = image.shape[:2]
    print(f"Saved {width}x{height} JPEG to {args.output} ({len(jpeg)} bytes)")


if __name__ == "__main__":
    main()
