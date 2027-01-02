"""Capture and inference run away from the interface thread."""
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event, Thread
from time import monotonic

import cv2 as cv

from .sources import Source, SourceError
from .session import Monitor, overlay


@dataclass
class Packet:
    image: object
    result: object
    report: dict
    fps: float


class Worker:
    def __init__(self, kind, value, settings, reference):
        self.source = Source(kind, value)
        self.monitor = Monitor(settings, reference)
        self.packets = Queue(maxsize=1)
        self.cancel = Event()
        self.paused = Event()
        self.done = Event()
        self.error = None
        self.thread = Thread(target=self.run, name="local-inference", daemon=True)

    def start(self):
        self.thread.start()

    def latest(self):
        try:
            return self.packets.get_nowait()
        except Empty:
            return None

    def publish(self, packet):
        try:
            self.packets.put_nowait(packet)
        except Full:
            self.latest()
            self.packets.put_nowait(packet)

    def run(self):
        try:
            cv.setNumThreads(2)
            with self.source:
                self.process()
        except SourceError as exc:
            self.error = str(exc)
        except Exception:
            # Backends may include a camera URL in their exception. Never forward it.
            self.error = "Processing failed. Check the media and the installed model."
        finally:
            self.done.set()

    def process(self):
        live = self.source.kind in ("Webcam", "CCTV")
        begin = monotonic()
        rate_start = begin
        samples = 0
        rate = 0
        while not self.cancel.is_set():
            if self.paused.is_set() and not live:
                since = monotonic()
                while self.paused.is_set() and not self.cancel.wait(.05):
                    pass
                begin += monotonic() - since
                continue
            item = self.source.next()
            if item is None or self.cancel.is_set():
                break
            clock, frame = item
            now = monotonic()
            if live:
                clock = now - begin
            elif self.cancel.wait(max(0, clock - (now - begin))):
                break
            still = self.source.kind == "Image"
            result = self.monitor.analyze(frame, clock, still)
            rendered = overlay(frame, result, self.monitor.settings)
            samples += 1
            elapsed = monotonic() - rate_start
            if elapsed >= .75:
                rate = samples / elapsed
                samples = 0
                rate_start = monotonic()
            self.publish(Packet(rendered, result, self.monitor.report(), rate))
