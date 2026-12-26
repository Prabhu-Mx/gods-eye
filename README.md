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


## Phase 2: stationary camera calibration (development branch)

With both cameras fixed and upright, put a reference mark on the floor between them.
Define +X to the right of the forward direction and +Y forwards. Measure all floor
markers from this origin in metres (rear markers typically have negative Y).

Open the dashboard through the same SSH tunnel and visit
http://localhost:8080/calibration. Select a camera and capture a snapshot. Click each
visible floor marker, enter its measured X and Y coordinates, and add it as a fit
point. Use a minimum of six distributed fit points: for example, three rows of two
points at X = -0.3 and +0.3 metres with Y = 0.5, 1.0 and 1.5 metres, adjusted to
your camera view. Use negative Y coordinates behind the origin. Add two separately
measured check points inside the fitted area. Choose "Independent check" for these;
they are not used to fit the transform.

Fit and save, then repeat for the other camera. The dashboard and
`/api/detections` will report each detection's `world` position (X, Y, and
range from the shared origin) when its approximate ground contact point is inside
the calibrated area. The saved calibration is `calibration.local.json` on the Pi
and is intentionally excluded from Git. Camera paths and image resolutions must
match. Clear and redo calibration whenever camera tilt, mounting position,
orientation or resolution changes.

The provisional indoor check flag requires a fit RMS error at most 0.15 m and at
least two distinct independent check points inside the fitted area, each with
error at most 0.20 m. These are development thresholds, not verified performance
claims. Position estimates can still be wrong. No extrapolation outside the
fitted image region is provided.

### Calibration tests

```bash
/usr/bin/python3 -m unittest discover -s tests -v
```

The tests use synthetic projective points and verify calibration storage, rejection
of degenerate points and exclusion of out-of-region estimates. They do not test
physical camera accuracy. Current limitations: fixed camera, flat ground,
uncorrected lens distortion, and approximate bounding-box ground contact.
No moving-platform compensation, object tracking or 3D rendering yet.


## Phase 3: live spatial view (development branch)

Open http://localhost:8080/world via the existing SSH tunnel. The dashboard
places each detection at its estimated X/Y position, with colour indicating
front or rear camera. The 3D and top views share the same world coordinates,
a metre grid, and the calibrated floor regions. Only detections whose saved
calibration passes the indoor checks and whose ground point falls inside the
fitted region are placed. Objects outside the visible grid remain listed.

Each camera now has a simple same-class bounding-box tracker. Track IDs
(e.g. F-1 and R-1) are temporary and unique within a camera for one running
process. They can change after occlusion, fast movement, or misclassification.
There is no cross-camera deduplication, tracking identity, or velocity
estimation. Object shapes and heights in the scene are illustrative.

Your existing ignored calibration.local.json file stays on the Pi when
switching branches, provided you use the same checkout and camera paths.
Do not move the cameras without recalibrating.

Run all tests:

```bash
/usr/bin/python3 -m unittest discover -s tests -v
```

This remains a stationary indoor demonstration; no obstacle warning,
lane reconstruction, vehicle control, or moving-platform tilt compensation.


## Phase 4: live video surround view (development branch)

Open http://localhost:8080/avm using the existing SSH tunnel. The page projects
real front and rear camera frames onto an 8 x 8 m ground plane using each saved
calibration. The virtual camera can rotate, tilt and change height in the browser.
The original camera feeds and object view remain available. The default is top view;
if WebGL is unavailable, a fixed top view is provided instead.

Only the measured calibration hull is textured. Unknown areas remain hatched;
there is no invented scenery, side coverage, depth reconstruction or object shape
recovery. Camera overlaps use front-camera priority. Tall objects distort because
all pixels are projected onto the floor. Unchecked calibrations and stale frames
are excluded unless the user enables the explicit unchecked calibration preview
(stale frames are always excluded). Existing local calibration is preserved.

The stream is generated on request, with a 512 x 512 JPEG and a 250 ms pause
between requests. Actual speed depends on Pi load, Hailo inference and network.
Camera frames are not synchronized. Coverage is the percentage of the 8 x 8 m
canvas containing projected calibrated camera pixels, not a 360-degree field of view.

Run the existing test command; test_avm includes synthetic geometry, validation,
compositing and an OpenCV rendering test. This is a stationary experiment, not a
cycling or driving aid. Keep the mount fixed and repeat calibration after any change.


## Phase 5: bird's-eye video only

This branch starts without Hailo, model files, object detection or tracking.
Run the same command `/usr/bin/python3 app.py`. The default page at
http://localhost:8080 is now the live bird's-eye view; /avm is an alias.
Raw camera feeds are at /cameras and the existing calibration at /calibration.
The previous AI implementation remains in phase-4-live-avm.
The browser targets up to 10 view refreshes per second (not guaranteed); the
reported FPS is browser refresh rate, not camera capture FPS or total latency.
Only fresh frames within the measured calibration hull are projected. Existing
calibration remains stored on the Pi; recalibrate after moving either camera.
The narrow initial hallway calibration still limits coverage. For broader view,
use wider measured markers and repeat the independent checks on level ground.
No side-camera imagery, road safety functions or hidden-scene reconstruction.


## Phase 6: live relative depth

Use HailoRT 4.20.0 and SCDepthV3 for Hailo-8L (Model Zoo v2.14).
Download the model on the Pi (not into Git):

```bash
mkdir -p ~/.cache/gods-eye/models
wget -O ~/.cache/gods-eye/models/scdepthv3.hef https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.14.0/hailo8l/scdepthv3.hef
```

Run `/usr/bin/python3 app.py`. Open http://localhost:8080/depth (also the root page).
The existing ground-plane page remains at /avm and the raw feeds at /cameras.
The optional DEPTH_HEF environment variable overrides the default model path.
The two USB cameras share a single Hailo inference worker. Per-camera inference
FPS is measured on the Pi, not the browser. RGB and depth in each panel are from
the same capture. No object detection is performed. Raw video and AVM remain
available if the depth model fails to load.

Preprocessing (RGB resize, normalization embedded in the HEF) and dequantized
logit conversion follow Hailo Model Zoo v2.14 SCDepthV3 configuration:
https://github.com/hailo-ai/hailo_model_zoo/blob/v2.14/hailo_model_zoo/core/postprocessing/depth_estimation_postprocessing.py

The per-frame colour map is relative; there is no metric scale, shared inter-camera
scale, temporal reconstruction, 3D point cloud, or novel viewpoint rendering yet.
SCDepthV3 is an indoor-trained model; outdoor performance must be evaluated.
No navigation or safety use. The model is externally downloaded and not committed.
