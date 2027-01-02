"""PatchLens public API. Frame input is OpenCV BGR, uint8."""
import os

os.environ.setdefault("OPENCV_IO_MAX_IMAGE_PIXELS", "20000000")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")

from .detector import Detector, Finding, Reference
from .monitors import HealthMonitor, MotionMonitor, Zone
from .session import Monitor, Settings

__version__ = "0.1.0"
__all__ = ["Detector", "Finding", "Reference", "HealthMonitor", "MotionMonitor",
           "Zone", "Monitor", "Settings"]
