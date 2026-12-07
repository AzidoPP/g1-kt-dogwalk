"""Read-only G1 telemetry viewer and single-class YOLO annotation server."""
import argparse
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import threading
import time
from urllib.parse import parse_qs, urlsplit
import uuid

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


@dataclass
class Frame:
    key: str
    jpeg: bytes
    width: int
    height: int
    source: str
    stamp: float


class Store:
    def __init__(self, offline, output):
        self.offline = offline
        self.output = output
        self.lock = threading.RLock()
        self.frames = {}
        self.recent = OrderedDict()
        self.pins = OrderedDict()
        self.channels = {}
        self.topics = {}
        self.selected = ''
        self.notes = {}
        self.session = uuid.uuid4().hex[:12]
        self.serial = 0
        self.video = None

    def put(self, source, img, key=None):
        ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not ok:
            return
        self.put_jpeg(source, jpg.tobytes(), img.shape[1], img.shape[0], key)

    def put_jpeg(self, source, jpeg, width, height, key=None):
        with self.lock:
            self.serial += 1
            frame = Frame(key or f'{self.session}-{self.serial}', jpeg, width, height, source, time.time())
            self.frames[source] = frame
            if source in ('rgb', 'usb'):
                self.recent[frame.key] = frame
                while len(self.recent) > 80:
                    self.recent.popitem(last=False)

    def measure(self, key, value):
        with self.lock:
            self.channels[key] = dict(value=value, stamp=time.time())

    def snapshot(self):
        with self.lock:
            now = time.time()
            return dict(offline=self.offline, now=now, topics=self.topics,
                        video=self.video.status() if self.video else None,
                        selected=self.selected, notes=self.notes.copy(),
                        channels=self.channels.copy(),
                        frames={k: dict(key=f.key, stamp=f.stamp) for k, f in self.frames.items()})

    def pin(self, key):
        with self.lock:
            frame = self.recent.get(key) or self.pins.get(key)
            if not frame:
                raise ValueError('画面已过期，请恢复画面再冻结')
            self.pins[key] = frame
            if len(self.pins) > 32:
                self.pins.popitem(last=False)

    def save(self, key, box, negative):
        with self.lock:
            frame = self.pins.get(key)
            if frame is None:
                raise ValueError('请重新冻结当前帧')
            if box is None and negative is True:
                label = ''
            else:
                if not isinstance(box, list) or len(box) != 4 or not all(
                    type(v) in (int, float) and math.isfinite(v) for v in box
                ):
                    raise ValueError('请先框出 KT 或选择空场')
                x, y, w, h = box
                if negative or min(x, y) < 0 or min(w, h) <= 0 or x+w > 1.000001 or y+h > 1.000001:
                    raise ValueError('框超出图像')
                label = f'0 {x+w/2:.7f} {y+h/2:.7f} {w:.7f} {h:.7f}\n'
            # Keep saved examples out of the training set until explicitly imported.
            mode = 'video' if self.video else ('replay' if self.offline else 'live')
            base = self.output / mode / self.session
            image = base / 'images' / (key+'.jpg')
            lab = base / 'labels' / (key+'.txt')
            meta = base / 'metadata' / (key+'.json')
            if image.exists():
                if lab.read_text() != label:
                    raise ValueError('这帧已有不同标注，请保留原样或离线编辑')
                return str(image)
            for p in (image, lab, meta):
                p.parent.mkdir(parents=True, exist_ok=True)
            info = dict(source=frame.source, frame_id=key, received_unix=frame.stamp,
                        replay=self.offline, width=frame.width, height=frame.height,
                        classes=['tianracer_kt'])
            if self.video:
                info.update(capture_group=self.video.group, video=self.video.name,
                            frame_number=int(key.rsplit('-', 1)[1]))
            for p, data in [(lab, label.encode()), (meta, json.dumps(info).encode()),
                            (image, frame.jpeg)]:
                temp = p.with_suffix('.tmp')
                temp.write_bytes(data)
                os.replace(temp, p)
            return str(image)


class LabelVideo:
    def __init__(self, path, sample_fps):
        self.capture = cv2.VideoCapture(str(path))
        self.total = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        if not self.capture.isOpened() or self.total <= 0 or not fps > 0:
            raise ValueError('无法读取视频，请使用普通 MP4 文件')
        self.step = max(1, round(fps / sample_fps))
        self.index = 0
        self.name = path.name
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        self.group = digest.hexdigest()

    def status(self):
        return dict(index=self.index, total=self.total, step=self.step, name=self.name)

    def seek(self, store, index):
        if type(index) is not int or not 0 <= index < self.total:
            raise ValueError('视频帧超出范围')
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self.capture.read()
        if not ok:
            raise ValueError(f'无法读取第 {index + 1} 帧')
        store.put('rgb', image, key=f'{store.session}-{index}')
        self.index = index


def depth_view(raw_mm):
    scaled = (255 - np.clip(raw_mm, 0, 5000) * (255.0 / 5000)).astype('uint8')
    view = cv2.applyColorMap(scaled, cv2.COLORMAP_TURBO)
    view[raw_mm == 0] = 0
    return view


def cloud_view(points):
    xyz = points[np.isfinite(points).all(axis=1) & (points != 0).any(axis=1)]
    step = max(1, len(xyz) // 1600)
    subset = xyz[::step]
    subset = subset[(np.abs(subset[:, :2]) <= 6).all(axis=1)]
    return dict(total=len(xyz), points=np.round(subset[:, :2], 2).tolist())


def replay(store, folder):
    for source, name in [('rgb', 'G1-RealSense-RGB.png'), ('depth', 'G1-RealSense-Depth-mm.png'),
                         ('usb', 'S100-USB-view-003406.jpg')]:
        path = folder / name
        if path.is_file():
            img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
            if img is not None:
                store.put(source, depth_view(img) if source == 'depth' else img)
    ply = folder / 'G1-MID360-live-8333.ply'
    if ply.is_file():
        raw = ply.read_bytes().split(b'end_header\n', 1)[1]
        store.measure('cloud', cloud_view(np.frombuffer(raw, '<f4').reshape(-1, 3)))


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, data, kind='application/json; charset=utf-8', extra=None):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == '/':
            return self.reply(200, (HERE/'index.html').read_bytes(), 'text/html; charset=utf-8')
        if url.path == '/api/state':
            return self.reply(200, self.server.store.snapshot())
        if url.path == '/api/frame':
            source = parse_qs(url.query).get('source', [''])[0]
            with self.server.store.lock:
                f = self.server.store.frames.get(source)
            if f:
                return self.reply(200, f.jpeg, 'image/jpeg', {
                    'X-Frame-Id': f.key, 'X-Frame-Stamp': str(f.stamp),
                    'X-Viewer-Time': str(time.time()),
                    'X-Viewer-Mode': 'replay' if self.server.store.offline else 'live',
                })
        self.reply(404, {'error': '暂无数据'})

    def do_POST(self):
        origin = self.headers.get('Origin')
        if origin and urlsplit(origin).netloc != self.headers.get('Host'):
            return self.reply(403, {'error': '来源不匹配'})
        try:
            n = int(self.headers.get('Content-Length', 0))
            if not 0 < n < 4096 or self.headers.get_content_type() != 'application/json':
                raise ValueError('无效请求')
            body = json.loads(self.rfile.read(n))
            if not isinstance(body, dict):
                raise ValueError('无效请求')
            s = self.server.store
            if self.path == '/api/pin':
                s.pin(body['key'])
            elif self.path == '/api/video':
                with s.lock:
                    if not s.video:
                        raise ValueError('请先用 --label-video 打开视频')
                    s.video.seek(s, body['index'])
            elif self.path == '/api/save':
                path = s.save(body['key'], body.get('box'), body.get('negative'))
                return self.reply(200, {'path': path})
            elif self.path == '/api/topic':
                with s.lock:
                    name = body['name']
                    if name and name not in s.topics:
                        raise ValueError('话题已离线')
                    s.selected = name
                    s.channels.pop('raw', None)
            else:
                return self.reply(404, {})
            self.reply(200, {})
        except (ValueError, TypeError, KeyError) as error:
            self.reply(400, {'error': str(error)})
        except OSError as error:
            self.reply(500, {'error': str(error)})

    def log_message(self, *args):
        pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    offline = p.add_mutually_exclusive_group()
    offline.add_argument('--replay', type=Path, metavar='CAPTURE_FOLDER')
    offline.add_argument('--label-video', type=Path, metavar='VIDEO')
    p.add_argument('--sample-fps', type=float, default=2, help='Suggested video label frames per second')
    p.add_argument('--bind', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--output', type=Path, default=HERE.parent/'data'/'kt')
    p.add_argument('--usb', help='Optional S100 camera, e.g. /dev/video0')
    head = p.add_mutually_exclusive_group()
    head.add_argument('--head-ssh', help='SSH login of G1 running ~/g1-rgbd-stream')
    head.add_argument('--head-sdk', action='store_true', help='Read G1 RGB from the factory DDS service')
    args = p.parse_args()
    if not math.isfinite(args.sample_fps) or args.sample_fps <= 0:
        p.error('--sample-fps must be positive')
    store = Store(bool(args.replay or args.label_video), args.output)
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    server.store = store
    if args.label_video:
        with store.lock:
            store.video = LabelVideo(args.label_video, args.sample_fps)
            store.video.seek(store, 0)
    elif args.replay:
        replay(store, args.replay)
    else:
        from live import start
        start(store, args)
    print(f'GUI http://{args.bind}:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if store.video:
            store.video.capture.release()


if __name__ == '__main__':
    main()
