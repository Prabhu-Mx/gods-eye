"""Ground-plane calibration using measured image/world correspondences.

World coordinates are metres: +X right, +Y forward, relative to a common
reference point. This is a planar, stationary-camera approximation.
"""
import json
import os
import threading
from pathlib import Path

import numpy as np


def _normalize(points):
    points = np.asarray(points, dtype=float)
    center = points.mean(axis=0)
    distance = np.linalg.norm(points - center, axis=1).mean()
    if distance < 1e-9:
        raise ValueError("Points must be spread out")
    s = np.sqrt(2) / distance
    transform = np.array([[s, 0, -s * center[0]],
                          [0, s, -s * center[1]], [0, 0, 1]])
    return (points - center) * s, transform


def _project(matrix, uv):
    q = np.asarray(matrix) @ np.array([uv[0], uv[1], 1.0])
    if not np.all(np.isfinite(q)) or abs(q[2]) < 1e-9:
        raise ValueError("Projection is undefined")
    xy = q[:2] / q[2]
    if not np.all(np.isfinite(xy)):
        raise ValueError("Projection is undefined")
    return xy


def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def _hull(points):
    points = sorted(set(tuple(p) for p in points))
    lower, upper = [], []
    for p in points:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(points):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _area(hull):
    return abs(sum(a[0]*b[1]-a[1]*b[0] for a, b in
                   zip(hull, hull[1:]+hull[:1]))) / 2


def _inside(hull, point):
    return len(hull) >= 3 and all(
        _cross(a, b, point) >= -1e-6
        for a, b in zip(hull, hull[1:]+hull[:1])
    )


def fit(points, width, height):
    if width < 1 or height < 1:
        raise ValueError("Invalid image size")
    if not isinstance(points, list) or not 6 <= len(points) <= 40:
        raise ValueError("Enter 6 to 40 measured points")
    clean = []
    for point in points:
        try:
            values = [float(point[k]) for k in ("u", "v", "x", "y")]
            kind = point.get("kind", "fit")
        except (KeyError, TypeError, ValueError, AttributeError):
            raise ValueError("Each point requires valid coordinates")
        u, v, x, y = values
        if (not all(np.isfinite(values)) or not 0 <= u < width
                or not 0 <= v < height or max(abs(x), abs(y)) > 100
                or kind not in ("fit", "check")):
            raise ValueError("Point outside allowed coordinates")
        clean.append(dict(zip(("u", "v", "x", "y"), values), kind=kind))

    training = [p for p in clean if p["kind"] == "fit"]
    checks = [p for p in clean if p["kind"] == "check"]
    if len(training) < 6:
        raise ValueError("At least six fitting points are required")
    if len({(p["u"], p["v"]) for p in training}) != len(training):
        raise ValueError("Fitting image points must be distinct")
    if len({(p["x"], p["y"]) for p in training}) != len(training):
        raise ValueError("Measured fitting locations must be distinct")
    if any((p["u"], p["v"]) in {(t["u"], t["v"]) for t in training}
           or (p["x"], p["y"]) in {(t["x"], t["y"]) for t in training} for p in checks):
        raise ValueError("Check points must be separate from fitting points")

    uv = np.array([[p["u"], p["v"]] for p in training])
    xy = np.array([[p["x"], p["y"]] for p in training])
    hull = _hull(uv.tolist())
    if _area(hull) < width * height * 0.005 or _area(_hull(xy.tolist())) < 0.01:
        raise ValueError("Points must cover a two-dimensional floor area")
    src, ti = _normalize(uv)
    dst, tw = _normalize(xy)
    rows = []
    for (u, v), (x, y) in zip(src, dst):
        rows.append([-u, -v, -1, 0, 0, 0, x*u, x*v, x])
        rows.append([0, 0, 0, -u, -v, -1, y*u, y*v, y])
    a = np.array(rows)
    if np.linalg.matrix_rank(a) < 8:
        raise ValueError("Degenerate calibration points")
    _, _, vh = np.linalg.svd(a)
    h = np.linalg.inv(tw) @ vh[-1].reshape(3, 3) @ ti
    h /= np.linalg.norm(h)
    if np.linalg.matrix_rank(h) < 3:
        raise ValueError("Calibration transform is singular")
    denominators = [(h @ np.array([*p, 1.0]))[2] for p in hull]
    if min(abs(d) for d in denominators) < 1e-9 or min(denominators) * max(denominators) <= 0:
        raise ValueError("Projection is unstable within fitted region")

    for p in clean:
        estimate = _project(h, [p["u"], p["v"]])
        p["error_m"] = round(float(np.linalg.norm(estimate - [p["x"], p["y"]])), 4)
        p["inside"] = _inside(hull, [p["u"], p["v"]])
    fit_rmse = float(np.sqrt(np.mean([p["error_m"]**2 for p in training])))
    check_rmse = (float(np.sqrt(np.mean([p["error_m"]**2 for p in checks])))
                  if checks else None)
    # A provisional indoor-test quality flag, not a safety certification.
    usable = (len(checks) >= 2
              and len({(p["u"], p["v"]) for p in checks}) == len(checks)
              and len({(p["x"], p["y"]) for p in checks}) == len(checks)
              and all(p["inside"] for p in checks)
              and fit_rmse <= 0.15
              and max(p["error_m"] for p in checks) <= 0.20)
    return {
        "width": width, "height": height, "points": clean, "matrix": h.tolist(),
        "hull": [list(p) for p in hull], "fit_rmse_m": round(fit_rmse, 4),
        "check_rmse_m": None if check_rmse is None else round(check_rmse, 4),
        "checks_passed": bool(usable)
    }


def estimate_point(model, uv, width, height):
    if not model or (width, height) != (model["width"], model["height"]):
        return None
    if not _inside(model["hull"], uv):
        return None
    try:
        x, y = _project(model["matrix"], uv)
    except ValueError:
        return None
    return {"x_m": round(float(x), 3), "y_m": round(float(y), 3),
            "range_m": round(float(np.hypot(x, y)), 3),
            "checks_passed": model["checks_passed"]}


class CalibrationStore:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.models = {}
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text())
                for name, record in data.items():
                    model = fit(record["points"], record["width"], record["height"])
                    model["camera_path"] = record.get("camera_path")
                    self.models[name] = model
            except (ValueError, KeyError, TypeError, OSError, np.linalg.LinAlgError) as exc:
                self.models = {}
                print(f"Calibration not loaded: {exc}", flush=True)

    def get(self, name, camera_path):
        with self.lock:
            record = self.models.get(name)
            return record if record and record.get("camera_path") == camera_path else None

    def save(self, name, camera_path, points, width, height):
        model = fit(points, width, height)
        model["camera_path"] = camera_path
        with self.lock:
            new = {**self.models, name: model}
            self._write(new)
            self.models = new
        return model

    def clear(self, name):
        with self.lock:
            new = {k: v for k, v in self.models.items() if k != name}
            self._write(new)
            self.models = new

    def _write(self, data):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, indent=2))
        os.replace(temp, self.path)
