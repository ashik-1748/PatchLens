"""Time-based event grouping, independent checks and privacy-limited reports."""
from collections import deque
from dataclasses import dataclass, asdict
import csv
import json
import math
from pathlib import Path

import cv2 as cv

from .detector import Detector, merge, validate_frame
from .monitors import MotionMonitor, Zone, HealthMonitor


@dataclass(frozen=True)
class Settings:
    screen: bool = True
    motion: bool = True
    health: bool = True
    threshold: float = .78
    motion_limit: float = .02
    persistence: int = 3
    zone: Zone = Zone()

    def __post_init__(self):
        if not 0.5 <= self.threshold <= 1:
            raise ValueError("Texture threshold out of range.")
        if not 0 < self.motion_limit < 1:
            raise ValueError("Invalid change fraction.")
        if not 1 <= self.persistence <= 30:
            raise ValueError("Invalid frame count.")


@dataclass(frozen=True)
class Event:
    seconds: float
    kind: str
    detail: str
    value: float


class Episodes:
    """Keep one notification per continuous condition. Re-arm after a quiet interval."""
    def __init__(self):
        self.state = {}
        self.items = deque(maxlen=2000)
        self.count = 0

    def observe(self, key, active, stamp, label, value, minimum=1):
        token = (key, label) if key == "Health" else key
        seen, last, announced = self.state.get(token, (0, -99, False))
        if stamp - last > 1.5:
            seen, announced = 0, False
        if active:
            seen += 1
            last = stamp
            if seen >= minimum and not announced:
                self.items.append(Event(round(stamp, 3), key, label, round(value, 4)))
                self.count += 1
                announced = True
        else:
            seen = 0
        self.state[token] = seen, last, announced
        return active and announced


@dataclass(frozen=True)
class Result:
    patches: tuple
    motion: object
    health: object
    warning: bool
    moving: bool


class Monitor:
    def __init__(self, settings=Settings(), reference=None, detector=None):
        self.settings = settings
        self.reference = reference
        self.detector = detector
        self.reset()

    def reset(self):
        self.movement = MotionMonitor()
        self.quality = HealthMonitor()
        self.events = Episodes()
        self.frames = 0
        self.last_time = 0.0
        self._last_boxes = ()

    def analyze(self, frame, seconds, still=False):
        validate_frame(frame)
        if not math.isfinite(seconds) or seconds < self.last_time:
            raise ValueError("Use nondecreasing, nonnegative seconds per source.")
        cfg = self.settings
        found = []
        if cfg.screen:
            if self.detector is None:
                self.detector = Detector()
            found = self.detector.find(frame, cfg.threshold)
        if self.reference is not None:
            found.extend(self.reference.find(frame))
        candidates = tuple(merge(found))
        minimum = 1 if still else cfg.persistence
        label = candidates[0].method if found else ""
        score = candidates[0].score if found else 0.
        # Suppress unrelated single-frame hits in different parts of the scene.
        if candidates and self._last_boxes:
            same = any(a.overlap(b) >= .10 for a in candidates for b in self._last_boxes)
            if not same:
                self.events.state.pop("Patch", None)
        self._last_boxes = candidates
        active = self.events.observe("Patch", bool(found), seconds, label, score, minimum)
        motion = None
        moving = False
        if cfg.motion and not still:
            motion = self.movement.check(frame, seconds, cfg.zone)
            moving = self.events.observe("Motion", motion.changed >= cfg.motion_limit,
                                         seconds, "Changed fraction", motion.changed, 2)
        health = None
        if cfg.health:
            health = self.quality.check(frame, seconds)
            for issue in ("Low detail", "Too dark", "Too bright", "Repeated frame"):
                value = {"Low detail": health.sharpness, "Repeated frame": health.repeated_seconds}
                self.events.observe("Health", issue == health.status, seconds, issue,
                                    value.get(issue, health.brightness), 1 if still else 2)
        self.frames += 1
        self.last_time = seconds
        return Result(candidates, motion, health, active, moving)

    def report(self):
        return {"format": "patchlens-1", "frames": self.frames,
                "duration_s": round(self.last_time, 3),
                "settings": asdict(self.settings),
                "reference_enabled": self.reference is not None,
                "event_count": self.events.count,
                "omitted": self.events.count - len(self.events.items),
                "events": [asdict(e) for e in self.events.items]}


def export_report(path, report):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=["seconds", "kind", "detail", "value"])
            writer.writeheader()
            writer.writerows(report["events"])
    elif path.suffix.lower() == ".json":
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    else:
        raise ValueError("Use .csv or .json")


def overlay(frame, result, settings):
    """Create an annotated copy, leaving the source array intact."""
    image = frame.copy()
    w, h = validate_frame(frame)
    weight = max(1, round(w / 330))
    if settings.motion and settings.zone != Zone():
        x, y, r, b = settings.zone.pixels(w, h)
        cv.rectangle(image, (x, y), (r - 1, b - 1), (255, 197, 106), weight)
    if result.moving:
        for x, y, r, b in result.motion.boxes[:8]:
            cv.rectangle(image, (x, y), (r - 1, b - 1), (206, 224, 78), 1)
    for patch in result.patches:
        x, y, r, b = patch.box
        ink = (60, 166, 255) if result.warning else (170, 209, 242)
        cv.rectangle(image, (x, y), (r - 1, b - 1), ink, weight + 1)
        if w < 280:
            continue
        name = f"{patch.method}  {patch.score:.2f}"
        scale = max(.42, min(.78, w / 1350))
        (tw, th), _ = cv.getTextSize(name, cv.FONT_HERSHEY_SIMPLEX, scale, 1)
        dx = min(x, w - tw - 13)
        dy = y if y > th + 14 else min(h - 2, b + th + 13)
        cv.rectangle(image, (dx, dy - th - 12), (dx + tw + 12, dy), ink, -1)
        cv.putText(image, name, (dx + 6, dy - 6), cv.FONT_HERSHEY_SIMPLEX,
                   scale, (30, 26, 14), 1, cv.LINE_AA)
    return image
