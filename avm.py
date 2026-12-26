"""Live ground-plane video reprojection for a stationary camera rig.

The source mask is limited to the measured calibration hull. Unknown regions
remain a labelled background; there is no image completion or 3D reconstruction.
"""
import numpy as np

RADIUS_M = 4.0
SIZE = 512


def ground_to_canvas(radius=RADIUS_M, size=SIZE):
    if not np.isfinite(radius) or radius <= 0 or size < 2:
        raise ValueError("Invalid ground view size")
    s = (size - 1) / (2 * radius)
    c = (size - 1) / 2
    return np.array([[s, 0, c], [0, -s, c], [0, 0, 1]], dtype=float)


def pixel_to_canvas(model, radius=RADIUS_M, size=SIZE):
    return ground_to_canvas(radius, size) @ np.asarray(model["matrix"], dtype=float)


def camera_status(item, model, now, preview=False):
    if item is None or not 0 <= now - item[1] <= 2:
        return "stale"
    if not model:
        return "not calibrated"
    if item[2].shape[:2] != (model["height"], model["width"]):
        return "resolution changed"
    if model["checks_passed"]:
        return "checked"
    return "unchecked preview" if preview else "unchecked"


def merge_layers(background, layers):
    """The first supplied camera owns overlaps; no invented blending."""
    result = background.copy()
    covered = np.zeros(background.shape[:2], dtype=bool)
    overlap = np.zeros_like(covered)
    for warped, mask in layers:
        valid = mask != 0
        overlap |= covered & valid
        new = valid & ~covered
        result[new] = warped[new]
        covered |= valid
    return result, covered, overlap


class AVMRenderer:
    def __init__(self, radius=RADIUS_M, size=SIZE):
        self.radius, self.size = radius, size
        self.cached = {}
        self.background = self._background()

    def _background(self):
        import cv2
        bg = np.full((self.size, self.size, 3), (24, 19, 14), np.uint8)
        s = (self.size - 1) / (2 * self.radius)
        for offset in range(-self.size, self.size * 2, 23):
            cv2.line(bg, (offset, 0), (offset-self.size, self.size), (36, 29, 23), 1)
        center = (self.size-1)//2
        for coord in range(-int(self.radius), int(self.radius)+1):
            p = int(round(center + coord*s))
            cv2.line(bg, (p, 0), (p, self.size-1), (49, 43, 37), 1)
            cv2.line(bg, (0, p), (self.size-1, p), (49, 43, 37), 1)
        return bg

    def _warp(self, name, frame, model):
        import cv2
        key = (tuple(np.asarray(model["matrix"]).ravel()),
               tuple(tuple(p) for p in model["hull"]), model["width"], model["height"])
        cached = self.cached.get(name)
        if cached is None or cached[0] != key:
            matrix = pixel_to_canvas(model, self.radius, self.size)
            mask = np.zeros(frame.shape[:2], dtype=np.uint8)
            hull = np.rint(np.array(model["hull"]) * 16).astype(np.int32)
            cv2.fillConvexPoly(mask, hull, 255, shift=4)
            # A small conservative border avoids bilinear sampling outside the hull.
            mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
            warped_mask = cv2.warpPerspective(
                mask, matrix, (self.size, self.size),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT
            )
            cached = (key, matrix, warped_mask)
            self.cached[name] = cached
        _, matrix, mask = cached
        warped = cv2.warpPerspective(
            frame, matrix, (self.size, self.size),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        )
        return warped, mask

    def render(self, frames, models, now, preview=False):
        import cv2
        states, layers, ages = {}, [], []
        for name in ("front", "rear"):
            item, model = frames.get(name), models.get(name)
            state = camera_status(item, model, now, preview)
            states[name] = state
            if state in ("checked", "unchecked preview"):
                layers.append(self._warp(name, item[2], model))
                ages.append(now - item[1])
        image, covered, overlap = merge_layers(self.background, layers)
        c = (self.size-1)//2
        # Reference annotation only; not camera imagery.
        cv2.drawMarker(image, (c, c), (220, 220, 220),
                       cv2.MARKER_CROSS, 11, 1, cv2.LINE_AA)
        ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 86])
        if not ok:
            raise RuntimeError("AVM JPEG encoding failed")
        return jpg.tobytes(), {
            "cameras": states,
            "coverage_pct": round(100*float(covered.mean()), 1),
            "overlap_pct": round(100*float(overlap.mean()), 1),
            "oldest_age_ms": round(1000*max(ages)) if ages else None,
            "radius_m": self.radius
        }
