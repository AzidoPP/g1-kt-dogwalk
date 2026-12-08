"""Serve the G1 head camera stream to the connected S100."""
import argparse
from pathlib import Path
from socketserver import BaseRequestHandler, TCPServer
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bind', default='192.168.123.164')
    parser.add_argument('--client', default='192.168.123.200')
    parser.add_argument('--camera', type=Path, default=Path.home() / 'g1-rgbd-stream')
    opts = parser.parse_args()

    class CameraHandler(BaseRequestHandler):
        def handle(self):
            if self.client_address[0] == opts.client:
                with subprocess.Popen([str(opts.camera)], stdout=self.request) as camera:
                    camera.wait()

    TCPServer.allow_reuse_address = True
    with TCPServer((opts.bind, 8767), CameraHandler) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
