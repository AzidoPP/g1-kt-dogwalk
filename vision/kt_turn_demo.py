"""Turn in place toward a visible KT. Replay and live observation are dry by default."""
import argparse
import json
import math
from pathlib import Path
import shlex
import subprocess
import time
from urllib.request import urlopen

import cv2
import numpy as np

MAX_FRAME_AGE = 0.50
PULSE_SECONDS = 0.30


class TurnPolicy:
    def __init__(self, yaw_rate):
        self.rate = yaw_rate
        self.direction = ''
        self.candidate = ''

    def reset(self, action):
        self.direction = self.candidate = ''
        return action, 0.0

    def decide(self, box, width, height):
        if box is None:
            return self.reset('STOP LOST')
        x1, _, x2, y2 = box
        if y2 >= .97 * height:
            return self.reset('WAIT NEAR BOTTOM')
        offset = (x1 + x2) / (2 * width) - .5
        side = 'LEFT' if offset < 0 else 'RIGHT'
        start = .13
        end = .08
        if side == self.direction and abs(offset) >= end:
            return 'TURN ' + side, self.rate if side == 'LEFT' else -self.rate
        self.direction = ''
        if abs(offset) < start:
            return self.reset('WAIT CENTER')
        if self.candidate != side:
            self.candidate = side
            return 'WAIT CONFIRM ' + side, 0.0
        self.direction = side
        return 'TURN ' + side, self.rate if side == 'LEFT' else -self.rate


def paint(frame, action, yaw):
    line = f'{action}   yaw {yaw:+.2f} rad/s'
    height, width = frame.shape[:2]
    top = min(57, height // 5)
    cv2.rectangle(frame, (0, height-top), (width, height), (18, 23, 26), -1)
    cv2.putText(frame, line, (12, height-14), cv2.FONT_HERSHEY_SIMPLEX, .9,
                (64, 208, 255) if yaw else (232, 238, 238), 2, cv2.LINE_AA)


def command(action, yaw):
    return dict(action=action, vx=0.0, vy=0.0, vyaw=yaw, duration=PULSE_SECONDS)


def replay(args, policy):
    records = [json.loads(line) for line in args.detections.read_text(encoding='utf-8').splitlines()]
    cap = cv2.VideoCapture(str(args.video))
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or min(width, height, fps) <= 0:
        cap.release()
        raise ValueError('cannot open source video')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    log = args.output.with_suffix('.jsonl')
    if args.output.exists() or log.exists():
        cap.release()
        raise ValueError('choose a new output filename')
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    try:
        if not writer.isOpened():
            raise ValueError('cannot open output video')
        with log.open('w', encoding='utf-8') as stream:
            action, yaw = 'STOP LOST', 0.0
            next_tick = 0.0
            for frame_id, record in enumerate(records):
                ok, frame = cap.read()
                if not ok or record['frame'] != frame_id:
                    raise ValueError('video and detection log have different frames')
                stamp = record['time_s']
                box = record.get('box_xyxy')
                if box is None:
                    action, yaw = policy.reset('STOP LOST')
                elif stamp >= next_tick:
                    # Approximate the decision cadence of the live head camera.
                    action, yaw = policy.decide(box, width, height)
                    next_tick = stamp + .24
                if box:
                    x1, y1, x2, y2 = map(round, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (75, 225, 128), 3)
                row = dict(frame=frame_id, time_s=stamp, **command(action, yaw))
                stream.write(json.dumps(row)+'\n')
                paint(frame, action, yaw)
                writer.write(frame)
        if cap.read()[0] or not records:
            raise ValueError('video and detection log have different frames')
    finally:
        writer.release()
        cap.release()
    print(args.output, log, sep='\n')


def start_bridge(args):
    helper = Path(__file__).resolve().parents[1] / 's100/g1/tools/g1_turn_demo.py'
    source = shlex.quote(helper.read_text(encoding='utf-8'))
    command_line = f'~/g1/g1-python -u -c {source} {args.fsm}'
    return subprocess.Popen(['ssh', '-T', '-o', 'ConnectTimeout=5', '--', args.g1_ssh, command_line],
                            stdin=subprocess.PIPE, text=True)


def live(args, policy):
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    if model.names != {0: 'tianracer_kt'}:
        raise ValueError('expected a single-class KT checkpoint')
    url = args.viewer.rstrip('/')+'/api/frame?source=rgb'
    bridge = None
    remote_clock = None
    last = None
    last_action = None
    cv2.namedWindow('KT turn demo', cv2.WINDOW_NORMAL)
    try:
        while True:
            t0 = time.monotonic()
            expires = 0.0
            frame = None
            fresh_image = False
            try:
                with urlopen(url, timeout=.40) as reply:
                    if reply.headers.get('X-Viewer-Mode') != 'live':
                        raise ValueError('connect to the live G1 viewer with frame timestamps')
                    key = reply.headers['X-Frame-Id']
                    stamp = float(reply.headers['X-Frame-Stamp'])
                    remote_clock = float(reply.headers['X-Viewer-Time'])
                    expires = stamp + MAX_FRAME_AGE
                    if key != last and expires > remote_clock:
                        frame = cv2.imdecode(np.frombuffer(reply.read(), np.uint8), cv2.IMREAD_COLOR)
                        fresh_image = frame is not None
                        last = key
            except OSError:
                pass
            if fresh_image:
                result = model.predict(frame, imgsz=640, conf=.45, device=args.device, verbose=False)[0]
                box = None
                if len(result.boxes):
                    index = int(result.boxes.conf.argmax())
                    box = result.boxes.xyxy[index].tolist()
                if remote_clock + time.monotonic() - t0 >= expires:
                    action, yaw = policy.reset('STOP STALE')
                else:
                    action, yaw = policy.decide(box, frame.shape[1], frame.shape[0])
                if box:
                    x1,y1,x2,y2 = map(round, box)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), (75,225,128), 3)
            elif expires and remote_clock + time.monotonic() - t0 < expires:
                # A repeated frame neither confirms a target nor renews a motion pulse.
                if cv2.waitKey(30) & 0xff in (27, ord('q')):
                    break
                continue
            else:
                action, yaw = policy.reset('STOP STALE')
                frame = np.zeros((360, 640, 3), dtype=np.uint8)
            if args.g1_ssh and bridge is None and fresh_image and remote_clock + time.monotonic() - t0 < expires:
                print('Live G1 head frame received. Starting the authorized turn window.', flush=True)
                bridge = start_bridge(args)
                # Require new visual confirmation after enabling motion.
                action, yaw = policy.reset('WAIT ARMING')
            packet = command(action, yaw)
            if bridge is not None:
                if bridge.poll() is not None:
                    raise RuntimeError('G1 motion window ended')
                bridge.stdin.write(json.dumps(dict(packet, expires=expires))+'\n')
                bridge.stdin.flush()
            if action != last_action:
                print(json.dumps(packet), flush=True)
                last_action = action
            paint(frame, action, yaw)
            cv2.imshow('KT turn demo', frame)
            if cv2.waitKey(30) & 0xff in (27, ord('q')) or cv2.getWindowProperty(
                'KT turn demo', cv2.WND_PROP_VISIBLE
            ) < 1:
                break
    finally:
        if bridge:
            try:
                bridge.stdin.close()
                bridge.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                bridge.terminate()
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--yaw-rate', type=float, default=.25, help='Turn speed in rad/s, maximum 0.35')
    modes = p.add_subparsers(required=True)
    preview = modes.add_parser('replay')
    preview.add_argument('--video', type=Path, required=True)
    preview.add_argument('--detections', type=Path, required=True)
    preview.add_argument('--output', type=Path, required=True)
    preview.set_defaults(run=replay)
    camera = modes.add_parser('live')
    camera.add_argument('--viewer', required=True)
    camera.add_argument('--weights', type=Path, required=True)
    camera.add_argument('--device', default='0')
    camera.add_argument('--g1-ssh', help='Enable the timed G1 turn window on this S100 SSH login')
    camera.add_argument('--fsm', type=int, help='Previously verified standing motion FSM')
    camera.set_defaults(run=live)
    args = p.parse_args()
    if not math.isfinite(args.yaw_rate) or not 0 < args.yaw_rate <= .35:
        p.error('--yaw-rate must be positive and at most 0.35 rad/s')
    if getattr(args, 'g1_ssh', None):
        if args.fsm is None:
            p.error('--g1-ssh requires --fsm from a successful supervised G1 turn test')
        if input('G1 standing with tested remote takeover, open area, operator ready? Type TURN: ') != 'TURN':
            return
    try:
        args.run(args, TurnPolicy(args.yaw_rate))
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, ValueError) as error:
        p.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
