"""Launch the desktop by default. Batch mode accepts local files only."""
import os
import sys

os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"

from patchlens.cli import main

if __name__ == "__main__":
    sys.exit(main())
