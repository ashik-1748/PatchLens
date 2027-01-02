# PatchLens

PatchLens is a Windows desktop prototype for reviewing possible adversarial patches in local video. It marks irregular printed textures, searches for a known design, measures movement in a chosen area and warns when a feed goes dark or repeats. Processing runs on the laptop. A camera supplies frames through USB or a direct local RTSP stream.

![PatchLens reviewing an artificial parcel, with the texture outlined in orange](docs/demo.png)

**What an alert means.** A region resembles the textures used during training or matches the supplied print. Only a separate comparison against an object detector can establish whether a patch changes that detector's output. Ordinary print can trigger alerts. A missed alert does not establish safety.

## Start on Windows

Use 64-bit Python 3.12 with Tk. From a terminal in the folder containing run.py, use these PowerShell commands. The full interpreter path works without activating a virtual environment.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
~~~

If the Python launcher cannot find 3.12, install the 64-bit Python 3.12 distribution with Tcl/Tk and the Python launcher, then open a fresh terminal. A portable build can instead be opened by extracting its entire folder and double-clicking PatchLens.exe. Keep the adjacent _internal directory. No GPU, API key, cloud service or training step is needed.

1. Click **Run demo**. During the 14-second simulation, a parcel moves across the frame, a texture appears at 2.4 seconds and the lights dim at 10 seconds. Orange identifies a review candidate. A thin green outline shows motion.
2. When the demo finishes, choose **Export report**. Save JSON for settings and events or CSV for event rows. Switching input starts a new session and clears the old report.
3. Use **Open file** to compare [a plain parcel](examples/before.png) and [a printed parcel](examples/with_texture.png). Still images need only one frame. Video events normally require three consecutive patch candidates.
4. Click **Webcam**, select 0 and allow camera access. If busy, close other camera apps or try 1. A lighted test print is available [here](examples/test_card.png). Face the square toward the camera and try several distances. This synthetic card has no verified effect on an object detector.
5. For an exact print, stop playback and select **Add reference image**. Use a tight square crop. Uncheck **Patch screening** to isolate reference matching. Remove the reference to disable that search.
6. To restrict motion, stop at a useful view, choose **Draw motion zone**, drag a box, and reopen the same input. The blue rectangle controls motion alone. Clear it when changing viewpoints.
7. For your own CCTV or NVR, enable RTSP according to the vendor manual. Connect the laptop to the same trusted private network. Paste the camera's exact viewer URL in **CCTV stream**. An illustrative format is `rtsp://192.168.1.20:554/live`. Stream paths differ. Only private IPv4 literals are accepted. Cloud-only cameras may need a local recording exported as MP4 instead.

## How to interpret the results

The neural network estimates local texture, independently of the objects in a scene. A separate grayscale template search can recognize one known print. The two scores have different meanings. Both are uncalibrated. A score displayed as 1.00 may reflect rounding. Motion and camera checks run independently even with the detector turned off.

| Test, per image | Flagged positives | Flagged clean images | Correct box |
|---|---:|---:|---:|
| 120 synthetic pairs, seed 14251 | 58/120 | 1/120 | 47/120 |
| Course development data, tuned on this set | 55/80 | 1/80 | Unavailable |

Correct box means intersection over union of at least 0.5 against the planted square. Generated positives are random patterns at several sizes after blur and JPEG compression. A separate test on physical cameras is essential. See [methods, limits and references](docs/METHODS.md) and [security, testing and privacy](SECURITY.md).

## Batch analysis and integration

Run the following from the project root. Use new output names for each run.

~~~powershell
.\.venv\Scripts\python.exe run.py --demo --out session.json
.\.venv\Scripts\python.exe run.py --input examples/with_texture.png --annotated review.png --out report.csv
.\.venv\Scripts\python.exe run.py --input sample.mp4 --zone 0.2,0.2,0.8,0.9 --out session2.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe benchmark.py
~~~

The optional companion program [Shift Review](examples/shift_review.py) imports the same public API and counts flagged frames in a local video. Install this package first and replace sample.mp4 with a real local filename.

~~~powershell
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\python.exe examples/shift_review.py sample.mp4
~~~

~~~python
from patchlens import Monitor, Settings
from patchlens.sources import read_image

camera = Monitor(Settings(motion=False))
result = camera.analyze(read_image("examples/with_texture.png"), 0, still=True)
for finding in result.patches:
    print(finding.method, finding.box, round(finding.score, 3))
~~~

For video, pass BGR uint8 frames and nondecreasing seconds to analyze. Create one Monitor per source and per thread. Call reset when switching sources. Box coordinates refer to the array passed in. The GUI reduces frames to a maximum long side of 960 pixels. Motion values are changed-area fractions, and health values represent luminance, Laplacian variance or repeated seconds, depending on the label. The last 2,000 event starts remain available in memory.

## Development

Run build_windows.cmd in the source root after creating .venv. PyInstaller creates dist/PatchLens. Preserve all runtime notices before sharing a binary. See [third-party notices](THIRD_PARTY.md). The training script and instructions are in [training](training/README.md). The prebuilt ONNX weights were trained on generated scenes.

This educational project used OpenAI Codex (Astra 6.3) for implementation, tests and documentation. The repository includes a companion example. No independent adoption is claimed. See [LICENSE](LICENSE) for the proposed MIT terms covering original project files.
