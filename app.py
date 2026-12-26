import cv2
import numpy as np
import time
import json
import threading
import os
from pathlib import Path
from calibration import CalibrationStore, estimate_point
from tracker import Tracker
from avm import AVMRenderer
from urllib.parse import urlsplit, parse_qs

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from hailo_platform import (
    HEF, VDevice, ConfigureParams, HailoStreamInterface,
    HailoSchedulingAlgorithm, InferVStreams,
    InputVStreamParams, OutputVStreamParams, FormatType
)

MODEL = os.environ.get("HEF_PATH", "/usr/share/hailo-models/yolov8s_h8l.hef")
WIDTH = 640
HEIGHT = 480
CONFIDENCE = 0.40
PORT = int(os.environ.get("PORT", "8080"))

CAMERAS = {
    "front": (os.environ.get("FRONT_CAMERA", "/dev/video0"), "MJPG", 30),
    "rear": (os.environ.get("REAR_CAMERA", "/dev/video2"), "YUYV", 15)
}

LABELS = (
    "person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,"
    "traffic light,fire hydrant,stop sign,parking meter,bench,"
    "bird,cat,dog,horse,sheep,cow,elephant,bear,zebra,giraffe,"
    "backpack,umbrella,handbag,tie,suitcase,frisbee,skis,"
    "snowboard,sports ball,kite,baseball bat,baseball glove,"
    "skateboard,surfboard,tennis racket,bottle,wine glass,cup,"
    "fork,knife,spoon,bowl,banana,apple,sandwich,orange,"
    "broccoli,carrot,hot dog,pizza,donut,cake,chair,couch,"
    "potted plant,bed,dining table,toilet,tv,laptop,mouse,"
    "remote,keyboard,cell phone,microwave,oven,toaster,sink,"
    "refrigerator,book,clock,vase,scissors,teddy bear,hair drier,"
    "toothbrush"
).split(",")

lock = threading.Lock()
stop = threading.Event()
latest = {}
images = {}
stats = {}
captures = {}
workers = []
ROOT = Path(__file__).resolve().parent
calibration = CalibrationStore(ROOT / "calibration.local.json")
trackers = {name: Tracker(name[0].upper()) for name in CAMERAS}
avm_renderer = AVMRenderer()
avm_lock = threading.Lock()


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


def preprocess(frame, iw, ih):
    h, w = frame.shape[:2]
    scale = min(iw / w, ih / h)
    nw, nh = round(w * scale), round(h * scale)
    px, py = (iw - nw) // 2, (ih - nh) // 2
    canvas = np.full((ih, iw, 3), 114, dtype=np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(frame, (nw, nh))
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return rgb[None, ...], scale, px, py


def postprocess(output, frame, iw, ih, scale, px, py):
    h, w = frame.shape[:2]
    detections = []
    if len(output) != len(LABELS):
        raise RuntimeError(f"Unexpected model output: {len(output)} classes")
    for class_id, boxes in enumerate(output):
        for box in boxes:
            y1, x1, y2, x2, score = map(float, box[:5])
            if score < CONFIDENCE:
                continue
            x1 = int(np.clip((x1 * iw - px) / scale, 0, w - 1))
            x2 = int(np.clip((x2 * iw - px) / scale, 0, w - 1))
            y1 = int(np.clip((y1 * ih - py) / scale, 0, h - 1))
            y2 = int(np.clip((y2 * ih - py) / scale, 0, h - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            label = LABELS[class_id]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 120), 2)
            cv2.putText(
                frame, f"{label} {score:.2f}", (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 120), 2
            )
            detections.append({
                "class": label,
                "confidence": round(score, 3),
                "bbox": [x1, y1, x2, y2],
                "ground_point": [(x1 + x2) / 2, y2]
            })
    return detections


HTML = """
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>God's Eye</title>
<style>
body {background:#10151d;color:#e8eef6;font-family:Arial,sans-serif;margin:24px;}
header {border-bottom:1px solid #303c4c;margin-bottom:24px;padding-bottom:15px;}
h1 {margin:0;font-size:28px;}
small {color:#96a9be;}
.grid {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px;}
.camera {background:#182331;border:1px solid #304359;border-radius:12px;overflow:hidden;}
.info {padding:14px;}
img {width:100%;display:block;min-height:100px;}
.status {color:#5ee6af;font-size:14px;}
pre {white-space:pre-wrap;line-height:1.5;}
@media(max-width:700px){.grid{grid-template-columns:1fr;}}
</style>
</head>
<body>
<header>
<h1>God's Eye</h1>
<small>Edge AI perception | Raspberry Pi + Hailo</small><p><a href="/calibration" style="color:#5ee6af">Calibrate cameras</a> · <a href="/world" style="color:#5ee6af">Live 3D view</a> · <a href="/avm" style="color:#5ee6af">Live video surround</a></p>
</header>
<div class="grid">
 <section class="camera">
 <div class="info"><b>Front camera</b>
 <p class="status" id="front">Waiting for frames</p></div>
 <img src="/stream/front" alt="Front camera feed">
 </section>
 <section class="camera">
 <div class="info"><b>Rear camera</b>
 <p class="status" id="rear">Waiting for frames</p></div>
 <img src="/stream/rear" alt="Rear camera feed">
 </section>
</div>
<h3>Live detections</h3>
<pre id="objects">Waiting for AI inference</pre>
<script>
async function refresh(){
 try{
  const res=await fetch('/api/detections');
  const data=await res.json();
  let lines=[];
  for(const name of ['front','rear']){
   const s=data[name];
   if(!s || !s.online){
    document.getElementById(name).textContent='Offline / waiting';
    continue;
   }
   document.getElementById(name).textContent=s.fps+' AI FPS | '+s.count+' objects';
   for(const d of s.detections){
    const pos=d.world;
    const label=pos?' | X '+pos.x_m.toFixed(2)+' m, Y '+pos.y_m.toFixed(2)+' m'+(pos.checks_passed?' (estimated)':' (unvalidated)'):' | position unavailable';
    lines.push(name.toUpperCase()+' | '+d.class+' | '+Math.round(d.confidence*100)+'%'+label);
   }
  }
  document.getElementById('objects').textContent=lines.join('\\n') || 'No objects detected';
 }catch(e){
  document.getElementById('objects').textContent='Connection lost';
 }
}
setInterval(refresh,750);
refresh();
</script>
</body>
</html>
"""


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
        if parsed.path == "/avm":
            body = (ROOT / "avm.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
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
        if self.path == "/world":
            body = (ROOT / "world.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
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
            if not item or time.monotonic() - item[1] > 3:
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

        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML.encode())
            return

        if self.path == "/api/detections":
            with lock:
                data = {
                    name: {
                        **value,
                        "online": time.monotonic() - value["updated"] < 3
                    }
                    for name, value in stats.items()
                }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
            return

        if self.path.startswith("/stream/"):
            name = self.path.split("/")[-1]
            if name not in CAMERAS:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last_seq = -1
            try:
                while not stop.is_set():
                    with lock:
                        item = images.get(name)
                    if item and item[0] != last_seq:
                        last_seq, jpg = item
                        header = (
                            "--frame\r\n"
                            "Content-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpg)}\r\n\r\n"
                        ).encode()
                        self.wfile.write(header)
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        self.send_error(404)


def main():
    if not os.path.isfile(MODEL):
        raise FileNotFoundError(MODEL)
    server = None
    try:
        hef = HEF(MODEL)
        inputs = hef.get_input_vstream_infos()
        outputs = hef.get_output_vstream_infos()
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError("Expected a single-input YOLO NMS model")
        ih, iw, channels = inputs[0].shape
        input_name = inputs[0].name
        output_name = outputs[0].name
        print(f"Model: {MODEL}")
        print(f"Input: {iw}x{ih}x{channels}")
        print(f"Output: {output_name}")

        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.NONE

        with VDevice(params) as device:
            config = ConfigureParams.create_from_hef(
                hef=hef, interface=HailoStreamInterface.PCIe
            )
            group = device.configure(hef, config)[0]
            input_params = InputVStreamParams.make(
                group, format_type=FormatType.UINT8
            )
            output_params = OutputVStreamParams.make(
                group, format_type=FormatType.FLOAT32
            )

            with InferVStreams(group, input_params, output_params) as pipeline:
                with group.activate():
                    open_cameras()
                    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
                    threading.Thread(
                        target=server.serve_forever, daemon=True
                    ).start()
                    print(f"God's Eye running on port {PORT}", flush=True)
                    previous_seq = {}
                    previous_time = {}
                    while not stop.is_set():
                        processed = False
                        for name in CAMERAS:
                            with lock:
                                item = latest.get(name)
                            if item is None:
                                continue
                            seq, captured_at, source = item
                            if previous_seq.get(name) == seq:
                                continue
                            if time.monotonic() - captured_at > 2:
                                continue
                            previous_seq[name] = seq
                            frame = source.copy()
                            tensor, scale, px, py = preprocess(frame, iw, ih)
                            result = pipeline.infer({input_name: tensor})
                            detections = postprocess(
                                result[output_name][0], frame, iw, ih, scale, px, py
                            )
                            frame_height, frame_width = frame.shape[:2]
                            model = calibration.get(name, CAMERAS[name][0])
                            for detection in detections:
                                # Bounding-box ground contact is only an approximation.
                                detection["world"] = estimate_point(
                                    model, detection["ground_point"],
                                    frame_width, frame_height
                                )
                            now = time.monotonic()
                            trackers[name].update(detections, now, frame_width, frame_height)
                            fps = 0.0
                            if name in previous_time:
                                fps = 1 / max(now - previous_time[name], 0.001)
                            previous_time[name] = now
                            ok, jpg = cv2.imencode(
                                ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75]
                            )
                            if ok:
                                with lock:
                                    images[name] = (seq, jpg.tobytes())
                                    stats[name] = {
                                        "fps": round(fps, 1),
                                        "count": len(detections),
                                        "detections": detections,
                                        "updated": now
                                    }
                            processed = True
                        if not processed:
                            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nStopping God's Eye")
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
