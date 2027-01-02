"""Separate dense texture screening and known-print matching."""
from dataclasses import dataclass
from pathlib import Path
import hashlib

import cv2 as cv
import numpy as np

MODEL_SHA256 = "2e85b63aac03625dadd4c949dc730050b6236dbf0179f5d8edc1341dded0625c"


def validate_frame(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Expected an 8-bit image array.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected three BGR channels.")
    height, width = image.shape[:2]
    if min(width, height) < 16 or height * width > 20_000_000:
        raise ValueError("Use an image between 16 pixels per side and 20 megapixels.")
    return width, height


@dataclass(frozen=True)
class Finding:
    """Box edges in source pixels, right and bottom exclusive."""
    method: str
    score: float
    box: tuple

    def overlap(self, other):
        left, top, right, bottom = self.box
        x, y, r, b = other.box
        w = max(0, min(r, right) - max(x, left))
        h = max(0, min(b, bottom) - max(y, top))
        a1 = (right - left) * (bottom - top)
        a2 = (r - x) * (b - y)
        return w * h / max(1, a1 + a2 - w * h)


def merge(findings, limit=5):
    kept = []
    priority = lambda item: (item.method == "Reference", item.score)
    for item in sorted(findings, key=priority, reverse=True):
        if all(item.overlap(old) < 0.25 for old in kept):
            kept.append(item)
        if len(kept) == limit:
            break
    return kept


class Reference:
    """Approximate grayscale search for one tightly cropped, roughly square print."""

    def __init__(self, bgr):
        w, h = validate_frame(bgr)
        if not 0.75 <= w / h <= 1.33:
            raise ValueError("Crop the reference closely around a square pattern.")
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
        if gray.std() < 12:
            raise ValueError("Choose a print that has more contrast.")
        self.tile = cv.resize(gray, (64, 64), interpolation=cv.INTER_LINEAR)
        self._bank = []
        for angle in (0, -12, 12):
            transform = cv.getRotationMatrix2D((31.5, 31.5), angle, 1)
            rotated = cv.warpAffine(self.tile, transform, (64, 64), borderValue=128)
            for side in (16, 20, 24, 28, 32, 38, 46, 55, 66, 79, 95, 114, 137):
                resized = cv.resize(rotated, (side, side), interpolation=cv.INTER_AREA)
                if resized.std() >= 7:
                    self._bank.append(resized)

    def find(self, bgr, threshold=0.63):
        width, height = validate_frame(bgr)
        gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
        scale = min(1, 400 / max(width, height))
        if scale < 1:
            gray = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        matches = []
        for template in self._bank:
            side = template.shape[0]
            if side > min(gray.shape):
                continue
            scores = cv.matchTemplate(gray, template, cv.TM_CCOEFF_NORMED)
            _, peak, _, (x, y) = cv.minMaxLoc(scores)
            if peak >= threshold:
                box = (round(x / scale), round(y / scale),
                       min(width, round((x + side) / scale)),
                       min(height, round((y + side) / scale)))
                matches.append(Finding("Reference", float(peak), box))
        return merge(matches)


class Detector:
    """A single worker owns each detector. Scores are uncalibrated."""
    def __init__(self):
        data = Path(__file__).with_name("texture.onnx").read_bytes()
        if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
            raise ValueError("Model integrity check failed. Reinstall the application.")
        self.net = cv.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))

    def heatmap(self, bgr, long_side):
        width, height = validate_frame(bgr)
        factor = long_side / max(height, width)
        rows = max(32, int(round(height * factor / 4)) * 4)
        cols = max(32, int(round(width * factor / 4)) * 4)
        resized = cv.resize(bgr, (cols, rows), interpolation=cv.INTER_AREA)
        blob = cv.dnn.blobFromImage(resized, 1 / 255., swapRB=True)
        self.net.setInput(blob)
        logits = self.net.forward()[0, 0]
        return 1 / (1 + np.exp(-logits.clip(-30, 30)))

    @staticmethod
    def regions(heat, width, height, threshold):
        sy, sx = height / heat.shape[0], width / heat.shape[1]
        binary = (heat > 0.52).astype("uint8")
        total, labels, stats, _ = cv.connectedComponentsWithStats(binary)
        for index in range(1, total):
            x, y, w, h, area = (int(v) for v in stats[index])
            if area < 9 or min(w, h) < 3:
                continue
            if area / (w * h) < 0.38 or not 0.42 <= w / h <= 2.4:
                continue
            if area > heat.size * 0.45:
                continue
            values = heat[labels == index]
            score = float(np.mean(np.sort(values)[area // 2:]))
            if score < threshold:
                continue
            box = (max(0, int(x * sx)), max(0, int(y * sy)),
                   min(width, round((x + w) * sx)), min(height, round((y + h) * sy)))
            yield Finding("Texture", score, box)

    @staticmethod
    def irregular(bgr, box):
        # Flat blocks, two-color grids and plain text often fool the texture network.
        left, top, right, bottom = box
        sample = bgr[top:bottom, left:right]
        if min(sample.shape[:2]) < 4:
            return False
        if max(sample.shape[:2]) > 40:
            sample = cv.resize(sample, (36, 36), interpolation=cv.INTER_AREA)
        edge_x = cv.absdiff(sample[:, 1:], sample[:, :-1]).max(axis=2)
        edge_y = cv.absdiff(sample[1:], sample[:-1]).max(axis=2)
        if min((edge_x > 40).mean(), (edge_y > 40).mean()) < .21:
            return False
        quantized = (sample.reshape(-1, 3) // 32).astype('int32')
        codes = quantized @ np.array([64, 8, 1], dtype='int32')
        counts = np.bincount(codes, minlength=2)
        concentration = np.partition(counts, -2)[-2:].sum() / codes.size
        # Repeated background grids often have nearly identical rows/columns at a lag.
        def repeated(array):
            steps = range(3, min(22, (len(array) * 2) // 3 + 1))
            deviation = max(1., float(array.std(axis=(0, 1)).mean()))
            return any(np.abs(array[k:] - array[:-k]).mean() / deviation < .34
                       for k in steps)
        gray = sample.astype('float32')
        if repeated(gray) and repeated(gray.transpose(1, 0, 2)):
            return False
        return concentration < .73

    def find(self, bgr, threshold=0.78):
        if not 0.5 <= threshold <= 1:
            raise ValueError("Threshold must be between 0.5 and 1.")
        w, h = validate_frame(bgr)
        long_side = max(h, w)
        scales = sorted({min(384, long_side), min(192, long_side)})
        candidates = []
        for size in scales:
            heat = self.heatmap(bgr, size)
            candidates.extend(self.regions(heat, w, h, threshold))
        return merge([item for item in candidates if self.irregular(bgr, item.box)])
