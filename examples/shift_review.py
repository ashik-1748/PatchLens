"""A separate console program consuming PatchLens as a library."""
from collections import Counter
import argparse
import json

from patchlens import Monitor, Settings
from patchlens.sources import Source


def inspect(filename):
    monitor = Monitor(Settings())
    first = {}
    counts = Counter()
    with Source("Video", filename) as stream:
        while True:
            item = stream.next()
            if item is None:
                break
            t, image = item
            result = monitor.analyze(image, t)
            flags = {"patch_review": result.warning, "motion": result.moving,
                     "health_warning": result.health.status != "Normal"}
            for label, active in flags.items():
                if active:
                    counts[label] += 1
                    first.setdefault(label, round(t, 2))
    return {"frames": monitor.frames, "first_seconds": first, "flagged_frames": dict(counts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local_video")
    print(json.dumps(inspect(parser.parse_args().local_video), indent=2))
