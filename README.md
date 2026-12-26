# God's Eye

A local edge AI vehicle perception proof of concept built around a Raspberry Pi 5 and a Hailo-8L AI accelerator.

## Phase 1: dual-camera detection

Two USB cameras feed a single shared YOLOv8 inference pipeline. The browser dashboard shows annotated live camera feeds, object classes, confidence scores, object counts and instantaneous inference frame rates. A JSON endpoint provides bounding boxes and estimated ground-contact **pixel** coordinates for future calibration and tracking.

The initial application was demonstrated on a 4 GB Pi 5 running Debian 12 Bookworm with HailoRT firmware 4.20.0. The tested camera modes were 640×480 MJPEG for the front camera and 640×480 YUYV for the rear camera. The repository version preserves that pipeline while making camera paths configurable; it requires a hardware smoke test after deployment.

## Requirements

- Raspberry Pi 5 and Hailo-8L (13 TOPS).
- Two Linux V4L2 USB cameras.
- Compatible HailoRT Python bindings, NumPy and OpenCV (system Python).
- A compatible 80-class YOLOv8 model with Hailo NMS output, defaulting to `/usr/share/hailo-models/yolov8s_h8l.hef`.
- SSH access from a separate computer; no local display required.

Use the existing working Hailo installation rather than replacing or upgrading its driver or firmware just for this project. The HEF model is installed separately and is not distributed in this repository.

## Verify the Pi

```bash
hailortcli fw-control identify
v4l2-ctl --list-devices
ls -l /dev/v4l/by-id/
usr/bin/python3 -c "import cv2, numpy, hailo_platform; print('Python modules OK')"
ls -l /usr/share/hailo-models/yolov8s_h8l.hef
```

## Deploy

Run these commands on the Pi, not on the laptop. If an older copy is already running, stop it with Ctrl+C before starting this version; the cameras and Hailo device cannot be assumed to be available to two processes at once.

```bash
git clone https://github.com/Prabhu-Mx/gods-eye.git ~/gods-eye-repo
cd ~/gods-eye-repo
/usr/bin/python3 app.py
```

Use stable device paths from `/dev/v4l/by-id/` when possible, or override the default camera paths as follows:

```bash
FRONT_CAMERA=/dev/video0 REAR_CAMERA=/dev/video2 /usr/bin/python3 app.py
```

| Environment variable | Default |
| --- | --- |
| FRONT_CAMERA | /dev/video0 |
| REAR_CAMERA | /dev/video2 |
| HEF_PATH | /usr/share/hailo-models/yolov8s_h8l.hef |
| PORT | 8080 |

The dashboard listens on loopback only. In a separate terminal on your personal computer, start an SSH tunnel (replace the placeholders with your Pi login and address):

```bash
ssh -N -L 8080:127.0.0.1:8080 PI_USER@PI_ADDRESS
```

Open http://localhost:8080 in the browser. For updates, stop the running application on the Pi, run `git pull --ff-only` inside the checkout, and restart.

## Endpoints

| Path | Purpose |
| --- | --- |
| / | Browser dashboard |
| /stream/front | Front annotated MJPEG |
| /stream/rear | Rear annotated MJPEG |
| /api/detections | Latest detection metadata by camera |

Bounding boxes and ground points are image pixels, not measured distances. Frame rates are instantaneous readings, not sustained benchmarks.

## Roadmap

- Phase 2: camera orientation, calibration, ground-plane projection, and validation against measured distances.
- Phase 3: object tracking and an original 3D visualisation.
- Phase 4: additional cameras and multi-camera fusion.
- Phase 5: optional separate local voice assistant.

## Safety and privacy

This is a research and demonstration project, not a driving aid or safety-critical system. It provides no steering, braking or vehicle control. Test with stationary equipment and verify calibration. Do not rely on detection results when driving. The application serves live images in memory and does not intentionally record video. Keep the service behind SSH or other appropriate access controls; never publish camera footage, device-specific secrets, or credentials.

GitHub is the source of truth; the Pi holds a deployment checkout. There is no requirement to store source files on the personal laptop.
