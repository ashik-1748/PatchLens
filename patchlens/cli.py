"""Offline video analysis, image marking and desktop launcher."""
import argparse
import json
from pathlib import Path
import sys

import cv2 as cv

from . import Monitor, Settings, Reference, Zone
from .session import export_report, overlay
from .sources import STILLS, Source, SourceError, read_image


def zone_arg(text):
    try:
        values = tuple(float(item) for item in text.split(","))
        if len(values) != 4:
            raise ValueError
        return Zone(*values)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use x1,y1,x2,y2 such as 0,0,1,1") from exc


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Local image or video")
    source.add_argument("--demo", action="store_true")
    p.add_argument("--reference", type=Path, help="Tightly cropped print")
    p.add_argument("--threshold", type=float, default=.78)
    p.add_argument("--no-textures", action="store_true")
    p.add_argument("--no-motion", action="store_true")
    p.add_argument("--no-health", action="store_true")
    p.add_argument("--zone", type=zone_arg, default=Zone())
    p.add_argument("--out", type=Path, help="New JSON or CSV file")
    p.add_argument("--annotated", type=Path, help="New PNG for an image input")
    return p


def run(args):
    if args.input:
        kind = "Image" if args.input.suffix.lower() in STILLS else "Video"
    else:
        kind = "Demo"
    if args.annotated and (kind != "Image" or args.annotated.suffix.lower() != ".png"):
        raise ValueError("Use --annotated only with an image and a PNG destination.")
    for path in (args.out, args.annotated):
        if path and path.exists():
            raise ValueError("Destination exists. Choose a different filename.")
    cfg = Settings(screen=not args.no_textures, health=not args.no_health,
                   motion=not args.no_motion, zone=args.zone, threshold=args.threshold)
    reference = Reference(read_image(args.reference)) if args.reference else None
    monitor = Monitor(cfg, reference)
    with Source(kind, args.input) as source:
        while True:
            item = source.next()
            if item is None:
                break
            seconds, frame = item
            result = monitor.analyze(frame, seconds, kind == "Image")
            if args.annotated:
                ok, png = cv.imencode(".png", overlay(frame, result, cfg))
                if not ok:
                    raise ValueError("Could not create the image.")
                args.annotated.write_bytes(png.tobytes())
    return monitor.report()


def main():
    cv.setNumThreads(2)
    if len(sys.argv) == 1:
        from .ui import main as desktop
        desktop()
        return 0
    p = parser()
    args = p.parse_args()
    if not (args.input or args.demo):
        p.error("Choose --input FILE or --demo.")
    try:
        report = run(args)
        if args.out:
            export_report(args.out, report)
        elif sys.stdout:
            print(json.dumps(report, indent=2))
        return 0
    except (OSError, ValueError, cv.error, SourceError) as exc:
        if sys.stderr:
            print(str(exc) if isinstance(exc, (ValueError, SourceError)) else "Read/write error.",
                  file=sys.stderr)
        return 2
