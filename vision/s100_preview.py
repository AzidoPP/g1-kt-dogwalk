"""S100 CPU preview of KT detection using OpenCV and a single-class YOLO ONNX."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
import threading
import time
from urllib.request import urlopen

import cv2
import numpy as np


def frames(viewer, rgbd):
    if rgbd:
        with socket.create_connection((rgbd, 8767), timeout=6) as conn, conn.makefile('rb') as stream:
            while True:
                header = stream.readline(128).split()
                if len(header) != 2 or header[0] != b'RGBD1':
                    return
                raw = stream.read(640 * 480 * 5)
                if len(raw) != 640 * 480 * 5:
                    return
                rgb = np.frombuffer(raw[:921600], np.uint8).reshape(480, 640, 3).copy()
                depth = np.frombuffer(raw[921600:], '<u2').reshape(480, 640)
                yield rgb, depth * float(header[1])
    else:
        while True:
            with urlopen(viewer + '/api/frame?source=rgb', timeout=4) as response:
                frame = cv2.imdecode(np.frombuffer(response.read(), np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                yield frame, None


def annotate(net, rgb, depth, size):
    h, w = rgb.shape[:2]
    scale = min(size / w, size / h)
    rw, rh = round(w * scale), round(h * scale)
    x, y = (size-rw)//2, (size-rh)//2
    padded = np.full((size, size, 3), 114, np.uint8)
    padded[y:y+rh, x:x+rw] = cv2.resize(rgb, (rw, rh))
    net.setInput(cv2.dnn.blobFromImage(padded, 1/255, swapRB=True))
    preds = net.forward().reshape(5, -1)
    i = int(preds[4].argmax())
    cx, cy, bw, bh, score = map(float, preds[:, i])
    label = 'S100 | KT not detected'
    if score >= .35:
        l = int(np.clip((cx-bw/2-x)/scale, 0, w-1))
        r = int(np.clip((cx+bw/2-x)/scale, 0, w-1))
        t = int(np.clip((cy-bh/2-y)/scale, 0, h-1))
        b = int(np.clip((cy+bh/2-y)/scale, 0, h-1))
        cv2.rectangle(rgb, (l, t), (r, b), (50, 255, 80), 3)
        label = f'S100 | KT {score:.2f}'
    cv2.rectangle(rgb, (0, 0), (min(w, 370), 38), (18, 30, 26), -1)
    cv2.putText(rgb, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .8, (180, 255, 190), 2)
    if depth is None:
        return rgb
    colors = cv2.applyColorMap(np.uint8(np.clip(depth/4, 0, 1)*255), cv2.COLORMAP_TURBO)
    colors[depth == 0] = 0
    return np.hstack((rgb, colors))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('model')
    p.add_argument('--bind', default='192.168.127.10')
    p.add_argument('--rgbd')
    p.add_argument('--size', type=int, default=320)
    opts = p.parse_args()
    net = cv2.dnn.readNetFromONNX(opts.model)
    latest = None

    def capture():
        nonlocal latest
        while True:
            try:
                for rgb, depth in frames('http://' + opts.bind + ':8765', opts.rgbd):
                    ok, jpeg = cv2.imencode('.jpg', annotate(net, rgb, depth, opts.size))
                    if ok:
                        latest = (time.monotonic(), jpeg.tobytes())
            except (OSError, cv2.error) as error:
                print(error, flush=True)
            time.sleep(.5)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split('?', 1)[0] == '/frame.jpg':
                snapshot = latest
                if not snapshot or time.monotonic() - snapshot[0] > 5:
                    self.send_error(503, 'Waiting for camera')
                    return
                data = snapshot[1]
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            camera_label = 'G1 RGB + Depth' if opts.rgbd else 'G1 RGB'
            self.wfile.write(("<title>KT Live</title><body style=\"background:#10231e;color:white\">"
                             f'<p id="status" data-camera="{camera_label}">Waiting for G1 camera...</p>').encode())
            self.wfile.write(b"""
<img id="view" style="width:100%;height:90vh;object-fit:contain">
<script>
const view=document.getElementById('view'), statusLine=document.getElementById('status');
async function refresh(){
  try {
    const r=await fetch('/frame.jpg',{cache:'no-store'});
    if(!r.ok) throw Error('Waiting for G1 camera...');
    const old=view.src;
    view.src=URL.createObjectURL(await r.blob());
    if(old.startsWith('blob:')) URL.revokeObjectURL(old);
    statusLine.textContent='LIVE | '+statusLine.dataset.camera+' | KT on S100';
  } catch(e) {statusLine.textContent='Waiting for fresh G1 frame...';}
  setTimeout(refresh,200);
}
refresh();
</script></body>""")

        def log_message(self, *_):
            pass

    threading.Thread(target=capture, daemon=True).start()
    ThreadingHTTPServer((opts.bind, 8766), Handler).serve_forever()


if __name__ == '__main__':
    main()
