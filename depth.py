"""SCDepthV3 relative depth, using the Hailo Model Zoo v2.14 HEF.

No object detection. Depth values are model-scale estimates, not metres.
"""
import os
import threading
import time
from pathlib import Path

import numpy as np

MODEL = Path(os.environ.get("DEPTH_HEF", "~/.cache/gods-eye/models/scdepthv3.hef")).expanduser()
INPUT_SHAPE = (256, 320, 3)
OUTPUT_SHAPE = (256, 320, 1)


def decode_depth(logits):
    """Convert dequantized output logits to relative depth.

    Formula: Hailo Model Zoo v2.14 SCDepthV3 postprocessing.
    """
    a = np.asarray(logits, dtype=np.float32)
    if a.shape == (1, *OUTPUT_SHAPE):
        a = a[0]
    if a.shape != OUTPUT_SHAPE:
        raise ValueError(f"Unexpected depth output shape: {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("Non-finite model output")
    sigmoid = 1.0 / (1.0 + np.exp(-np.clip(a[..., 0], -60, 60)))
    return 1.0 / (10.0 * sigmoid + 0.009)


def display_indices(depth):
    """Near = warm, far = cool. Per-frame contrast, not comparable distances."""
    values = np.asarray(depth, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid depth map")
    low, high = np.percentile(values, (2, 98))
    if high - low < 1e-6:
        return np.full(values.shape, 128, np.uint8)
    return np.rint(255 * (1 - np.clip((values - low) / (high - low), 0, 1))).astype(np.uint8)


class DepthWorker:
    def __init__(self, latest, capture_lock, stop, names=("front", "rear")):
        self.latest, self.capture_lock, self.stop = latest, capture_lock, stop
        self.names = tuple(names)
        self.lock = threading.Lock()
        self.results = {}
        self.state = "Starting"
        self.error = None

    def snapshot(self, name):
        with self.lock:
            item = self.results.get(name)
            state = self.state
            error = self.error
        if state != "Running" or item is None or time.monotonic() - item["captured_at"] > 2:
            return None, {"state": state if state != "Running" else "Waiting for fresh frame", "error": error}
        return item["jpeg"], {
            "state": "Live", "fps": item["fps"], "inference_ms": item["inference_ms"],
            "age_ms": round(1000 * (time.monotonic() - item["captured_at"])),
            "seq": item["seq"]
        }

    def run(self):
        # Import only inside this worker; raw video and AVM remain available on failure.
        try:
            self._run()
        except Exception as exc:
            with self.lock:
                self.state, self.error = "Error", str(exc)
                self.results.clear()
            print(f"Depth worker failed: {exc}", flush=True)

    def _run(self):
        import cv2
        from hailo_platform import (
            HEF, VDevice, ConfigureParams, HailoStreamInterface,
            HailoSchedulingAlgorithm, InferVStreams, InputVStreamParams,
            OutputVStreamParams, FormatType
        )
        if not MODEL.is_file():
            raise FileNotFoundError(f"Depth HEF not found: {MODEL}")
        hef = HEF(str(MODEL))
        inputs, outputs = hef.get_input_vstream_infos(), hef.get_output_vstream_infos()
        if (len(inputs) != 1 or len(outputs) != 1 or
                tuple(inputs[0].shape) != INPUT_SHAPE or tuple(outputs[0].shape) != OUTPUT_SHAPE):
            raise RuntimeError("Expected SCDepthV3 256x320 RGB input and single-channel output")
        params = VDevice.create_params()
        params.scheduling_algorithm = HailoSchedulingAlgorithm.NONE
        seen, previous, rates = {}, {}, {}
        with VDevice(params) as device:
            config = ConfigureParams.create_from_hef(hef=hef, interface=HailoStreamInterface.PCIe)
            group = device.configure(hef, config)[0]
            inp = InputVStreamParams.make(group, format_type=FormatType.UINT8)
            out = OutputVStreamParams.make(group, format_type=FormatType.FLOAT32)
            with InferVStreams(group, inp, out) as pipeline:
                with group.activate():
                    with self.lock:
                        self.state = "Running"
                    print("SCDepthV3 relative depth running", flush=True)
                    while not self.stop.is_set():
                        processed = False
                        for name in self.names:
                            if self.stop.is_set():
                                break
                            with self.capture_lock:
                                item = self.latest.get(name)
                            if item is None or item[0] == seen.get(name) or time.monotonic() - item[1] > 2:
                                continue
                            seq, captured_at, frame = item
                            seen[name] = seq
                            # Model Zoo uses RGB resized directly; normalization is embedded in HEF.
                            resized = cv2.resize(frame, (320, 256), interpolation=cv2.INTER_LINEAR)
                            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                            started = time.monotonic()
                            result = pipeline.infer({inputs[0].name: rgb[None, ...]})
                            elapsed = (time.monotonic() - started) * 1000
                            depth = decode_depth(result[outputs[0].name])
                            colored = cv2.applyColorMap(display_indices(depth), cv2.COLORMAP_TURBO)
                            # Upscale back to the captured image aspect ratio. Both panels
                            # are from exactly the same capture, not independent live frames.
                            h, w = frame.shape[:2]
                            panel_w, panel_h = 320, max(1, round(320 * h / w))
                            pair = np.concatenate((
                                cv2.resize(frame, (panel_w, panel_h)),
                                cv2.resize(colored, (panel_w, panel_h))
                            ), axis=1)
                            ok, jpeg = cv2.imencode(".jpg", pair, [cv2.IMWRITE_JPEG_QUALITY, 82])
                            if not ok:
                                raise RuntimeError("Depth preview JPEG encoding failed")
                            now = time.monotonic()
                            if name in previous:
                                rate = 1 / max(now - previous[name], .001)
                                rates[name] = 0.8 * rates.get(name, rate) + 0.2 * rate
                            previous[name] = now
                            with self.lock:
                                self.results[name] = {"seq": seq, "captured_at": captured_at,
                                    "jpeg": jpeg.tobytes(), "depth": depth,
                                    "fps": round(rates.get(name, 0), 1), "inference_ms": round(elapsed, 1)}
                            processed = True
                        if not processed:
                            self.stop.wait(.01)
