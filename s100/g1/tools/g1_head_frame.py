"""Read JPEGs from the factory G1 video service."""

import argparse
import math
from pathlib import Path
import struct
import sys
import time

import cv2
import numpy as np
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.go2.video.video_client import VideoClient


def read_jpeg(client):
    code, sample = client.GetImageSample()
    if code != 0 or not sample:
        raise SystemExit(f"G1 video service returned code {code} without a JPEG")
    jpeg = bytes(sample)
    if not jpeg.startswith(b"\xff\xd8"):
        raise SystemExit("G1 returned data without a JPEG header")
    return jpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("output", nargs="?", type=Path, help="Destination JPEG path")
    destination.add_argument("--stream", action="store_true",
                             help="Write length-prefixed JPEGs to stdout")
    parser.add_argument("--interface", default="eth0")
    parser.add_argument("--timeout", type=float, default=4.0)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a positive number of seconds")

    # Keep SDK output away from the binary stream.
    output = None
    if args.stream:
        import os
        output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

    ChannelFactoryInitialize(0, args.interface)
    client = VideoClient()
    client.SetTimeout(args.timeout)
    client.Init()
    if output is not None:
        with output:
            while True:
                started = time.monotonic()
                jpeg = read_jpeg(client)
                output.write(struct.pack("!I", len(jpeg)))
                output.write(jpeg)
                output.flush()
                time.sleep(max(0, 0.25 - (time.monotonic() - started)))

    jpeg = read_jpeg(client)
    image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit("Could not decode the G1 JPEG")

    args.output.write_bytes(jpeg)
    height, width = image.shape[:2]
    print(f"Saved {width}x{height} JPEG to {args.output} ({len(jpeg)} bytes)")


if __name__ == "__main__":
    main()
