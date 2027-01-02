"""Camera health checks and zone motion. Both work without a patch model."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .detector import validate_frame


@dataclass(frozen=True)
class Zone:
    """Normalized bounds, independent of display or camera resolution."""
    left: float = 0
    top: float = 0
    right: float = 1
    bottom: float = 1

    def __post_init__(self):
        if not 0 <= self.left < self.right <= 1:
            raise ValueError("Invalid horizontal bounds.")
        if not 0 <= self.top < self.bottom <= 1:
            raise ValueError("Invalid vertical bounds.")
        if self.right - self.left < .05 or self.bottom - self.top < .05:
            raise ValueError("Mark a larger area.")

    def pixels(self, width, height):
        return (int(width * self.left), int(height * self.top),
                min(width, int(np.ceil(width * self.right))),
                min(height, int(np.ceil(height * self.bottom))))


@dataclass(frozen=True)
class Motion:
    changed: float
    boxes: tuple


class MotionMonitor:
    def __init__(self):
        self.average = None
        self.last_zone = None
        self.last_time = None

    def check(self, frame, time_s, zone=Zone()):
        width, height = validate_frame(frame)
        x, y, r, b = zone.pixels(width, height)
        view = cv.cvtColor(frame[y:b, x:r], cv.COLOR_BGR2GRAY)
        small = cv.resize(view, (192, 108), interpolation=cv.INTER_AREA)
        gray = cv.GaussianBlur(small, (7, 7), 0)
        if self.average is None or self.last_zone != zone or time_s < self.last_time:
            self.average = gray.astype('float32')
            self.last_zone = zone
            self.last_time = time_s
            return Motion(0, ())
        delta = gray.astype('float32') - self.average
        # Discount a global lighting change.
        mask = (np.abs(delta - np.median(delta)) > 28).astype('uint8')
        mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, _, stats, _ = cv.connectedComponentsWithStats(mask)
        boxes = []
        pixels = 0
        for index in range(1, count):
            left, top, w, h, area = (int(v) for v in stats[index])
            if area < 60:
                continue
            pixels += area
            boxes.append((x + left * (r - x) // 192, y + top * (b - y) // 108,
                          x + (left + w) * (r - x) // 192,
                          y + (top + h) * (b - y) // 108))
        elapsed = max(.016, min(1, time_s - self.last_time))
        cv.accumulateWeighted(gray, self.average, float(1 - np.exp(-elapsed / 1.4)))
        self.last_time = time_s
        return Motion(pixels / mask.size, tuple(boxes))


@dataclass(frozen=True)
class Health:
    brightness: float
    sharpness: float
    repeated_seconds: float
    status: str


class HealthMonitor:
    def __init__(self):
        self.previous = None
        self.last_change = 0

    def check(self, frame, time_s):
        validate_frame(frame)
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        sample = cv.resize(gray, (256, 144), interpolation=cv.INTER_AREA)
        brightness = float(sample.mean())
        sharpness = float(cv.Laplacian(sample, cv.CV_32F).var())
        if self.previous is None or not np.array_equal(sample, self.previous):
            self.last_change = time_s
        self.previous = sample
        repeated = max(0, time_s - self.last_change)
        if brightness < 26:
            status = "Too dark"
        elif brightness > 235:
            status = "Too bright"
        elif repeated >= 4:
            status = "Repeated frame"
        elif sharpness < 25:
            status = "Low detail"
        else:
            status = "Normal"
        return Health(brightness, sharpness, repeated, status)
