"""Small per-camera tracker for the stationary prototype.

Associates same-class image boxes by overlap/centre displacement. IDs are local
to the running process, not identity, and may change after occlusion.
"""
import math


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    area = max(0, x2-x1) * max(0, y2-y1)
    union = max(0, a[2]-a[0])*max(0, a[3]-a[1]) + max(0, b[2]-b[0])*max(0, b[3]-b[1]) - area
    return area / union if union else 0.0


def center(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


class Tracker:
    def __init__(self, prefix, ttl=0.8):
        self.prefix = prefix
        self.ttl = ttl
        self.next_id = 1
        self.tracks = {}

    def update(self, detections, now, width, height):
        self.tracks = {k: t for k, t in self.tracks.items()
                       if 0 <= now-t["time"] <= self.ttl}
        diagonal = max(1.0, math.hypot(width, height))
        candidates = []
        for index, det in enumerate(detections):
            box = det["bbox"]
            for key, track in self.tracks.items():
                if det["class"] != track["class"]:
                    continue
                overlap = iou(box, track["bbox"])
                dist = math.dist(center(box), center(track["bbox"])) / diagonal
                if overlap >= 0.15 or dist <= 0.06:
                    candidates.append((1-overlap+2*dist, key, index))
        used_ids, used_dets, matches = set(), set(), {}
        for _, key, index in sorted(candidates):
            if key in used_ids or index in used_dets:
                continue
            used_ids.add(key)
            used_dets.add(index)
            matches[index] = key
        for index, det in enumerate(detections):
            key = matches.get(index)
            if key is None:
                key = self.next_id
                self.next_id += 1
            self.tracks[key] = {"bbox": list(det["bbox"]), "class": det["class"], "time": now}
            det["track_id"] = f"{self.prefix}-{key}"
        return detections
