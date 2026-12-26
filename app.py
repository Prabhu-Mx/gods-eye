import cv2
import numpy as np
import time
import json
import threading
import os
from pathlib import Path
from calibration import CalibrationStore
from avm import AVMRenderer
from depth import DepthWorker
from urllib.parse import urlsplit, parse_qs

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
WIDTH = 640
HEIGHT = 480
PORT = int(os.environ.get("PORT", "8080"))

CAMERAS = {
    "front": (os.environ.get("FRONT_CAMERA", "/dev/video0"), "MJPG", 30),
    "rear": (os.environ.get("REAR_CAMERA", "/dev/video2"), "YUYV", 15)
}

lock = threading.Lock()
stop = threading.Event()
latest = {}
captures = {}
workers = []
ROOT = Path(__file__).resolve().parent
calibration = CalibrationStore(ROOT / "calibration.local.json")
avm_renderer = AVMRenderer()
avm_lock = threading.Lock()
depth_worker = DepthWorker(latest, lock, stop, CAMERAS)


def capture_worker(name, cap):
    seq = 0
    while not stop.is_set():
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.1)
            continue
        seq += 1
        with lock:
            latest[name] = (seq, time.monotonic(), frame)


def open_cameras():
    for name, (path, codec, fps) in CAMERAS.items():
        cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Cannot open {name}: {path}")
        captures[name] = cap
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*codec))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        print(
            f"{name}: {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x"
            f"{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} "
            f"@ {cap.get(cv2.CAP_PROP_FPS):.0f} FPS",
            flush=True
        )
        worker = threading.Thread(
            target=capture_worker, args=(name, cap), daemon=True
        )
        workers.append(worker)
        worker.start()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        prefix = "/api/calibration/"
        if not self.path.startswith(prefix):
            self.send_error(404)
            return
        name = self.path[len(prefix):]
        if name not in CAMERAS:
            self._json(404, {"error": "Unknown camera"})
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Expected JSON"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 32768:
                raise ValueError("Invalid request length")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Expected an object")
            if payload.get("clear") is True:
                calibration.clear(name)
                self._json(200, {"model": None})
                return
            width, height = payload.get("width"), payload.get("height")
            if type(width) is not int or type(height) is not int:
                raise ValueError("Expected integer image dimensions")
            with lock:
                item = latest.get(name)
            if not item or time.monotonic() - item[1] > 3:
                raise ValueError("No recent camera frame")
            actual_height, actual_width = item[2].shape[:2]
            if (width, height) != (actual_width, actual_height):
                raise ValueError("Image size has changed; capture a fresh snapshot")
            model = calibration.save(name, CAMERAS[name][0], payload.get("points"), width, height)
            self._json(200, {"model": model})
        except (ValueError, TypeError, KeyError, np.linalg.LinAlgError) as exc:
            self._json(400, {"error": str(exc)})
        except OSError:
            self._json(500, {"error": "Unable to save calibration on the Pi"})

    def do_GET(self):
        parsed = urlsplit(self.path)
        if parsed.path in ("/", "/depth"):
            body = (ROOT / "depth.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path.startswith("/api/depth/"):
            name = parsed.path.split("/")[-1]
            if name not in CAMERAS:
                self._json(404, {"error": "Unknown camera"})
                return
            body, metadata = depth_worker.snapshot(name)
            if body is None:
                self._json(503, metadata)
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Depth-Status", json.dumps(metadata, separators=(",", ":")))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        if parsed.path == "/avm":
            body = (ROOT / "avm.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path == "/api/avm/frame":
            preview = parse_qs(parsed.query).get("preview", ["0"])[0] == "1"
            try:
                with avm_lock:
                    with lock:
                        frames = dict(latest)
                    models = {name: calibration.get(name, CAMERAS[name][0])
                              for name in CAMERAS}
                    body, metadata = avm_renderer.render(
                        frames, models, time.monotonic(), preview
                    )
            except (ValueError, RuntimeError, cv2.error) as exc:
                self._json(503, {"error": str(exc)})
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-AVM-Status", json.dumps(metadata, separators=(",", ":")))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        if parsed.path == "/cameras":
            body = (ROOT / "cameras.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/calibration":
            body = (ROOT / "calibration.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path.startswith("/api/calibration/"):
            name = self.path.split("/")[-1]
            if name not in CAMERAS:
                self._json(404, {"error": "Unknown camera"})
                return
            self._json(200, {"model": calibration.get(name, CAMERAS[name][0])})
            return

        if self.path.startswith("/snapshot/"):
            name = self.path.split("/")[-1]
            if name not in CAMERAS:
                self.send_error(404)
                return
            with lock:
                item = latest.get(name)
            if not item or time.monotonic() - item[1] > 2:
                self.send_error(503, "Camera frame unavailable")
                return
            ok, jpg = cv2.imencode(".jpg", item[2], [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                self.send_error(503, "Snapshot encoding failed")
                return
            body = jpg.tobytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_error(404)


def main():
    server = None
    try:
        open_cameras()
        worker = threading.Thread(target=depth_worker.run, daemon=True)
        workers.append(worker)
        worker.start()
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"God's Eye depth mode on port {PORT} (no object detection)", flush=True)
        while not stop.wait(0.5):
            pass
    except KeyboardInterrupt:
        print("\\nStopping God's Eye")
    finally:
        stop.set()
        if server:
            server.shutdown()
            server.server_close()
        for worker in workers:
            worker.join(timeout=2)
        for cap in captures.values():
            cap.release()


if __name__ == "__main__":
    main()
