"""Local files or a single explicitly chosen camera, without a listening service."""
import ipaddress
import math
from pathlib import Path
from urllib.parse import urlsplit

import cv2 as cv
import numpy as np


from .demo import FPS, DURATION, demo_frame
from .detector import validate_frame

STILLS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEOS = {".mp4", ".m4v", ".avi", ".mov", ".mkv", ".webm"}
LAN = tuple(ipaddress.ip_network(s) for s in ("10.0.0.0/8", "172.16.0.0/12",
                                               "192.168.0.0/16"))


class SourceError(Exception):
    """A safe user-facing description with no address or device credentials."""


def local_file(path, extensions):
    text = str(path)
    if text.startswith(("//", "\\\\")) or "://" in text or "\0" in text:
        raise SourceError("Choose a file on this computer.")
    file = Path(text)
    if file.suffix.lower() not in extensions or not file.is_file():
        raise SourceError("Select a supported local image or video.")
    return file


def read_image(path):
    file = local_file(path, STILLS)
    if file.stat().st_size > 40 * 1024 * 1024:
        raise SourceError("Use an image smaller than 40 MB.")
    try:
        raw = np.frombuffer(file.read_bytes(), np.uint8)
        bgr = cv.imdecode(raw, cv.IMREAD_COLOR)
        validate_frame(bgr)
        return bgr
    except (OSError, cv.error, ValueError):
        raise SourceError("Cannot read this image. Use a valid image between 16 px and 20 MP.") from None


def validate_stream(address):
    """Conservative input policy for direct private IPv4 cameras."""
    error = "Use rtsp:// with your camera's private IPv4 address and stream path."
    if not address or len(address) > 1024 or "\\" in address or "#" in address:
        raise SourceError(error)
    if any(not 33 <= ord(ch) < 127 for ch in address):
        raise SourceError(error)
    try:
        parts = urlsplit(address)
        if parts.scheme != "rtsp" or parts.netloc.count("@") > 1:
            raise ValueError
        host = ipaddress.IPv4Address(parts.hostname or "")
        if not any(host in block for block in LAN):
            raise ValueError
        if parts.port == 0 or parts.netloc.endswith(":"):
            raise ValueError
        if not parts.path.startswith("/"):
            raise ValueError
    except ValueError:
        raise SourceError(error) from None
    return address


def bounded_frame(image):
    width, height = validate_frame(image)
    scale = 960 / max(width, height)
    if scale < 1:
        return cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    return image


class Source:
    def __init__(self, kind, value=None):
        self.kind = kind
        self._value = value
        self.device = None
        self.fps = FPS
        self.index = 0

    def __enter__(self):
        try:
            self.open()
            return self
        except Exception:
            self.close()
            raise

    def open(self):
        if self.kind in ("Demo", "Image"):
            return
        if self.kind == "Webcam":
            index = int(self._value)
            if not 0 <= index <= 9:
                raise SourceError("Choose a camera number from 0 to 9.")
            self.device = cv.VideoCapture(index)
            self.device.set(cv.CAP_PROP_FRAME_WIDTH, 800)
            self.device.set(cv.CAP_PROP_FRAME_HEIGHT, 450)
        elif self.kind == "Video":
            file = local_file(self._value, VIDEOS)
            self.device = cv.VideoCapture(str(file.resolve()), cv.CAP_FFMPEG)
        elif self.kind == "CCTV":
            address = validate_stream(self._value)
            options = [cv.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000, cv.CAP_PROP_READ_TIMEOUT_MSEC, 4000]
            self.device = cv.VideoCapture(address, cv.CAP_FFMPEG, options)
            self._value = None
        else:
            raise SourceError("Unknown input.")
        if not self.device.isOpened():
            raise SourceError("Cannot open input. Check access, device number or stream settings.")
        rate = self.device.get(cv.CAP_PROP_FPS)
        if math.isfinite(rate) and 1 <= rate <= 240:
            self.fps = rate

    def next(self):
        seconds = self.index / self.fps
        if self.kind == "Demo":
            if seconds >= DURATION:
                return None
            frame = demo_frame(seconds)
        elif self.kind == "Image":
            if self.index > 0:
                return None
            frame = read_image(self._value)
        else:
            ok, frame = self.device.read()
            if not ok or frame is None:
                if self.kind == "Video" and self.index > 0:
                    return None
                raise SourceError("No frames received. Check the source and try again.")
        self.index += 1
        return seconds, bounded_frame(frame)

    def close(self):
        if self.device is not None:
            self.device.release()
        self._value = None

    def __exit__(self, *_):
        self.close()
