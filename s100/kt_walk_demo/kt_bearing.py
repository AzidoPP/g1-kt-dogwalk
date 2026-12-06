"""Read KT's horizontal position in a regular camera image on the S100."""

import argparse
import json
import time

import cv2


TAG_ID = 23
DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
DETECTOR = cv2.aruco.ArucoDetector(DICTIONARY)


def locate(frame):
    corners, ids, _ = DETECTOR.detectMarkers(frame)
    if ids is None:
        return {"seen": False}
    targets = [box for box, ident in zip(corners, ids.ravel()) if ident == TAG_ID]
    if not targets:
        return {"seen": False}
    box = max(targets, key=cv2.contourArea)
    x = float(box.reshape(4, 2)[:, 0].mean()) / frame.shape[1]
    side = "left" if x < 0.4 else "right" if x > 0.6 else "center"
    return {"seen": True, "side": side, "x_fraction": round(x, 3)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--device", help="Linux capture device, e.g. /dev/video8")
    inputs.add_argument("--image", help="Test with a still image")
    args = parser.parse_args()
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            parser.exit(1, "Cannot read the image\n")
        print(json.dumps(locate(frame)))
        return
    capture = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    try:
        if not capture.isOpened():
            parser.exit(1, "Cannot open the camera\n")
        last_report = 0.0
        while True:
            ok, frame = capture.read()
            if not ok:
                parser.exit(1, "Camera stopped delivering frames\n")
            now = time.monotonic()
            if now - last_report >= 0.1:
                print(json.dumps(locate(frame)), flush=True)
                last_report = now
    except KeyboardInterrupt:
        pass
    finally:
        capture.release()


if __name__ == "__main__":
    main()
