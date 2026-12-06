"""Capture one KT dataset session as sparse JPEG frames on the S100."""

import argparse
import math
import time
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="New directory for this session")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--fps", type=float, default=2, help="Saved images per second")
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.seconds, args.fps)):
        parser.error("seconds and fps must be finite and positive")
    if args.session.exists():
        parser.error("session directory already exists")

    camera = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise SystemExit(f"Cannot open {args.device}")
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        for _ in range(15):
            if not camera.grab():
                raise SystemExit("Camera did not deliver frames")

        args.session.mkdir(parents=True)
        next_save = time.monotonic()
        deadline = next_save + args.seconds
        count = 0
        while time.monotonic() < deadline:
            ok, frame = camera.read()
            if not ok:
                raise SystemExit(f"Camera stopped after {count} saved images")
            now = time.monotonic()
            if now >= next_save:
                path = args.session / f"{count:04d}.jpg"
                if not cv2.imwrite(str(path), frame):
                    raise SystemExit(f"Cannot save {path}")
                count += 1
                next_save = now + 1 / args.fps
        print(f"Saved {count} images to {args.session}", flush=True)
        return 0 if count else 1
    finally:
        camera.release()


if __name__ == "__main__":
    raise SystemExit(main())
