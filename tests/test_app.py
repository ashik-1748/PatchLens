import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from patchlens import Detector, Monitor, Reference, Settings, Zone, MotionMonitor, HealthMonitor
from patchlens.cli import run, parser
from patchlens.demo import demo_frame, swatch
from patchlens.session import Episodes, export_report, overlay
from patchlens.sources import Source, SourceError, read_image, validate_stream
from patchlens.worker import Worker


class DetectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(2)
        cls.net = Detector()

    def test_clean_scene(self):
        self.assertFalse(self.net.find(demo_frame(0)))

    def test_position(self):
        finding = self.net.find(demo_frame(4))[0]
        x, y, r, b = finding.box
        self.assertTrue(x <= 365 <= r and y <= 275 <= b)

    def test_reject_empty_array(self):
        with self.assertRaises(ValueError):
            self.net.find(np.zeros((0, 0, 3), np.uint8))

    def test_model_integrity(self):
        with patch("patchlens.detector.MODEL_SHA256", "bad"):
            with self.assertRaises(ValueError):
                Detector()

    def test_reference(self):
        image = np.zeros((128, 128, 3), dtype='uint8')
        tile = cv.resize(swatch(), (32, 32))
        image[16:48, 32:64] = tile
        ref = Reference(tile)
        self.assertGreater(ref.find(image)[0].score, .9)
        self.assertEqual(ref.find(image * 0), [])

    def test_flat_reference(self):
        with self.assertRaises(ValueError):
            Reference(np.ones((48, 48, 3), np.uint8))

    def test_persistence_and_reset(self):
        monitor = Monitor(detector=self.net)
        self.assertFalse(monitor.analyze(demo_frame(3), 0).warning)
        self.assertFalse(monitor.analyze(demo_frame(3), .1).warning)
        self.assertTrue(monitor.analyze(demo_frame(3), .2).warning)
        monitor.reset()
        self.assertEqual(monitor.report()["events"], [])

    def test_still(self):
        m = Monitor(detector=self.net)
        frame = demo_frame(4)
        copy = frame.copy()
        result = m.analyze(frame, 0, still=True)
        self.assertTrue(result.warning)
        self.assertIsNone(result.motion)
        self.assertFalse(np.array_equal(overlay(frame, result, m.settings), copy))
        self.assertTrue(np.array_equal(copy, frame))


class OtherChecks(unittest.TestCase):
    def test_zone(self):
        small = MotionMonitor()
        zone = Zone(.5, 0, 1, 1)
        frame = np.zeros((120, 200, 3), np.uint8)
        small.check(frame, 0, zone)
        frame[20:90, 10:60] = 180
        self.assertEqual(small.check(frame, .1, zone).changed, 0)
        frame[20:90, 120:170] = 180
        self.assertGreater(small.check(frame, .2, zone).changed, .1)

    def test_invalid_zone(self):
        with self.assertRaises(ValueError):
            Zone(0, 0, float("nan"), 1)

    def test_no_model_needed(self):
        m = Monitor(Settings(screen=False))
        frame = np.zeros((48, 48, 3), np.uint8)
        self.assertEqual(m.analyze(frame, 0).health.status, "Too dark")
        self.assertIsNone(m.detector)

    def test_health(self):
        quality = HealthMonitor()
        frame = np.zeros((48, 48, 3), np.uint8)
        self.assertEqual(quality.check(frame+255, 1).status, "Too bright")
        self.assertEqual(quality.check(frame+128, 2).status, "Low detail")
        self.assertEqual(quality.check(frame+128, 7).status, "Repeated frame")

    def test_consecutive_health_conditions(self):
        monitor = Monitor(Settings(screen=False, motion=False))
        zero = np.zeros((48, 48, 3), np.uint8)
        for i, frame in enumerate([zero, zero, zero + 255, zero + 255]):
            monitor.analyze(frame, i / 10)
        details = [e["detail"] for e in monitor.report()["events"]]
        self.assertEqual(details, ["Too dark", "Too bright"])

    def test_time_order(self):
        m = Monitor(Settings(screen=False))
        m.analyze(demo_frame(0), 1)
        with self.assertRaises(ValueError):
            m.analyze(demo_frame(1), 0)

    def test_rearm(self):
        e = Episodes()
        for i in (0, .1, .2, 2, 2.1):
            e.observe("Motion", True, i, "Changed fraction", .4)
        self.assertEqual(len(e.items), 2)

    def test_report_limit(self):
        e = Episodes()
        for t in range(2100):
            e.observe("Health", True, 2*t, "Too dark", 0)
        self.assertEqual(e.count, 2100)
        self.assertEqual(len(e.items), 2000)


class BoundaryTests(unittest.TestCase):
    def test_rtsp_validation_never_connects(self):
        for bad in ("file:///etc/hosts", "http://192.168.1.2/stream", "rtsp://127.0.0.1/x",
                    "rtsp://8.8.8.8/live", "rtsp://10.0.0.2:90000/x",
                    "rtsp://10.0.0.2@public.example/x", "rtsp://a@b@10.1.1.1/live",
                    "rtsp://10.0.0.2/\n", "rtsp://10.0.0.1\\@10.2.0.1/x"):
            with self.assertRaises(SourceError):
                validate_stream(bad)
        good = "rtsp://192.168.0.5:554/live"
        self.assertEqual(validate_stream(good), good)

    def test_video_handle_closed(self):
        with patch("patchlens.sources.cv.VideoCapture") as cap:
            cap.return_value.isOpened.return_value = False
            with self.assertRaises(SourceError):
                with Source("Webcam", 0):
                    self.fail()
            cap.return_value.release.assert_called_once()

    def test_secret_not_reported(self):
        stream = "rtsp://viewer:examplepass@192.168.0.5/live"
        w = Worker("CCTV", stream, Settings(), None)
        with patch("patchlens.sources.cv.VideoCapture", side_effect=RuntimeError(stream)):
            w.run()
        self.assertTrue(w.done.is_set())
        text = json.dumps(w.monitor.report()) + w.error
        self.assertNotIn("examplepass", text)
        self.assertNotIn("192.168", text)

    def test_untrusted_types(self):
        for data in ("file.pkl", "https://example.com/photo.png", "file.pt", "//example/file.png"):
            with self.assertRaises(SourceError):
                read_image(data)

    def test_invalid_media(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "a.jpg"
            f.write_bytes(b"invalid")
            with self.assertRaises(SourceError):
                read_image(f)

    def test_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            image = Path(d) / "input.png"
            out = Path(d) / "out.png"
            image.write_bytes(cv.imencode(".png", demo_frame(3))[1].tobytes())
            args = parser().parse_args(["--input", str(image), "--annotated", str(out)])
            report = run(args)
            self.assertEqual(report["frames"], 1)
            self.assertTrue(out.is_file())
            with self.assertRaises(ValueError):
                run(args)
            export_report(out.with_suffix(".json"), report)
            export_report(out.with_suffix(".csv"), report)
            self.assertNotIn(d, str(report))


if __name__ == "__main__":
    unittest.main()
