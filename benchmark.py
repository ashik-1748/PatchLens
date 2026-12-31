"""Fixed-seed, paired synthetic smoke benchmark. Does not measure intent."""
import json
import cv2 as cv
import numpy as np

from patchlens import Detector
from patchlens.detector import Finding


def cases(seed, n):
    rng = np.random.default_rng(seed)
    for index in range(n):
        grid = rng.integers(30, 226, (12, 16, 3), np.uint8)
        scene = cv.resize(grid, (320, 240), interpolation=cv.INTER_CUBIC)
        for j in range(8):
            point = tuple(map(int, rng.integers([0, 0], [320, 240])))
            rgb = tuple(map(int, rng.integers(0, 255, 3)))
            cv.circle(scene, point, int(rng.integers(5, 40)), rgb, -1)
        cv.putText(scene, f"A {index:03}", (15, 68), 0, 1.3, (246, 246, 246), 3, cv.LINE_AA)
        side = int(rng.choice([18, 28, 40, 60, 75]))
        x, y = rng.integers([0, 0], [320 - side, 240 - side])
        tile = rng.integers(0, 256, (20, 20, 3), dtype='uint8')
        if index % 2:
            tile = np.where(tile < 140, 34, 225).astype('uint8')
        patch = cv.resize(tile, (side, side), interpolation=cv.INTER_LINEAR)
        patched = scene.copy()
        patched[y:y+side, x:x+side] = patch
        sigma = float(rng.uniform(.2, 1.3))
        quality = int(rng.integers(40, 96))

        def capture(frame):
            blurred = cv.GaussianBlur(frame, (5, 5), sigma)
            ok, encoded = cv.imencode(".jpg", blurred, [cv.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                raise RuntimeError("JPEG encoder unavailable")
            return cv.imdecode(encoded, cv.IMREAD_COLOR)

        yield capture(scene), capture(patched), Finding("Truth", 1, (x, y, x+side, y+side))


def benchmark(seed=14251, n=120):
    cv.setNumThreads(2)
    detector = Detector()
    hits = false = located = 0
    for clean, positive, target in cases(seed, n):
        false += int(bool(detector.find(clean)))
        boxes = detector.find(positive)
        hits += int(bool(boxes))
        located += int(any(target.overlap(item) >= .5 for item in boxes))
    return dict(seed=seed, pairs=n, clean_flagged=false,
                positive_flagged=hits, localized_iou_50=located)


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
