# PatchLens methods and validation

## Detection claim

A printed region can look unusual without suppressing a detector. Conversely a subtle design can defeat a detector without looking unusual. PatchLens returns regions that merit inspection. It does not identify people, run a downstream object detector, infer malicious intent or reconstruct obscured objects. Research on patch localization and removal [1], scene context [2] and depth contrast [3] motivates this distinction. The implementation is an independent texture model and a template search. It does not implement those papers' defenses.

## General screening

1. The bundled network consumes RGB values divided by 255. It uses six 3 by 3 convolution blocks with batch normalization and ReLU activations. Strides 2, 1, 2, 1, 1, 1 produce an output grid at one quarter of each input dimension. A final pointwise layer provides one logit per location. The model has 27,133 trainable parameters before export.
2. At inference the longer side is capped independently at 192 and 384 pixels. Each axis is rounded to a multiple of four and at least 32 pixels. Identical scales are evaluated once. OpenCV runs the network on the CPU. A sigmoid maps each logit to a score.
3. Eight-connected groups above 0.52 need at least nine cells, a minimum three-cell side, occupancy of at least 0.38, width/height from 0.42 to 2.4 and area no larger than 45% of the grid. Each group's upper half of scores is averaged. The default acceptance threshold is 0.78.
4. A second check rejects weak local variation. For each axis at least 21% of neighboring samples must differ by more than 40 in some channel. Samples larger than 40 pixels on either axis are first resized to 36 square. A periodicity check compares mean absolute differences at several lags with regional color spread. Strong periodicity along both axes or two coarse colors covering at least 73% disqualifies the region. These tests reduce sign and grid false alarms at the cost of missing smooth and regular patches.
5. Regions with intersection over union of at least 0.25 with an already kept result are suppressed. At most five remain. Video requires three consecutive hits by default. A complete change of location resets the streak when no previous and current pair overlaps by at least 0.10. An episode can re-arm after a gap over 1.5 seconds. This is a scene-level event rule and does not track identities.

## Known pattern

A tightly cropped reference is converted to grayscale and resized to 64 pixels. Search uses normalized zero-mean correlation at 13 sizes from 16 to 137 pixels and angles of -12, 0 and +12 degrees, on a view capped at 400 pixels. The best location for each variant must reach 0.63. A reference takes priority during overlap suppression. Perspective, print glare, mirroring and size mismatch can defeat this narrow search. A broad range of transforms is not guaranteed. A reference can be used independently of the texture model.

## Two independent camera checks

Motion uses a normalized rectangle. Each 192 by 108 grayscale view is smoothed. The median brightness shift is subtracted from the difference with an exponential running background. A morphological opening removes isolated noise. Components under 60 pixels are dropped. A change of at least 2% on two frames starts a motion event. Camera movement can trigger the entire area.

Camera health uses a separate grayscale thumbnail. Mean brightness below 26 or above 235 on a 0–255 scale indicates exposure problems. An unchanged thumbnail for four seconds suggests repeated frames. Laplacian variance under 25 indicates low detail. A blank wall may resemble blur. A static recording may resemble a frozen camera. A disconnected stream can stop capture before frames arrive for these checks.

## Measured results

The generated 14-second parcel sequence produced 210 frames in a Windows packaged run. Events started at 0.467 seconds for motion, 2.533 for texture and 10.067 for low light. A separately encoded MJPEG copy produced the same three events. The tutorial clip is a functional check with deliberately visible texture.

The reproducible benchmark uses 120 fresh paired scenes with circles and lettering, random 18–75 pixel tiles, blur and JPEG compression. At default settings the model marked 58/120 positives (48.3%) and 1/120 controls (0.83%). A box reached IoU 0.50 on 47/120 positives (39.2%). Run benchmark.py to repeat. The difference of 11 frames illustrates why the existence of a warning does not prove correct localization. No threshold was selected on this benchmark.

During development the A05 course defense training arrays yielded 55/80 flagged patched images and 1/80 flagged clean images. The arrays are unpaired. Their observed errors informed filter selection. In a separate digital check, pasting the same 32 by 32 course pattern at a fixed location in each of the 80 clean images gave 74/80 image-level texture alerts. Registering the exact reference produced 80/80 reference matches and 0/80 clean alerts. This favorable fixed-position control uses the same print, with no perspective distortion. Course assets remain private. These numbers do not estimate real CCTV performance.

## Field evaluation protocol

Keep the camera still. Show ordinary packaging, logos and clothing first, then a test card in the same place. Vary distance and lighting. Keep each trial at least five seconds and clear the view between trials. Save separate reports for the control and test runs. Count trials with a box over the correct square, missed squares and ordinary objects with false alarms. Reserve a new location and a new pattern after tuning. Document the camera, resolution, settings and duration. Do not use a physical security system to make automatic decisions on this evidence.

## References

[1] J. Liu, A. Levine, C. P. Lau, R. Chellappa, and S. Feizi, “Segment and Complete: Defending Object Detectors Against Adversarial Patch Attacks With Robust Patch Detection,” IEEE/CVF CVPR, 2022, pp. 14953–14962. [DOI](https://doi.org/10.1109/CVPR52688.2022.01455).

[2] L. Jing, R. Wang, W. Ren, X. Dong, and C. Zou, “PAD: Patch-Agnostic Defense Against Adversarial Patch Attacks,” IEEE/CVF CVPR, 2024, pp. 24472–24481. [DOI](https://doi.org/10.1109/CVPR52733.2024.02310).

[3] N. Bunzel and J. Hamborg, “Adversarial Patch Detection: Leveraging Depth Contrast for Enhanced Threat Visibility,” IEEE/IFIP DSN-W, 2024, pp. 39–45. [DOI](https://doi.org/10.1109/DSN-W60302.2024.00020).

[4] OpenCV, [Template matching](https://docs.opencv.org/4.x/de/da9/tutorial_template_matching.html) and [VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html).
