# Security and privacy

Use only trusted local media and a camera you control. Use the demonstration for public presentations. The desktop has no web listener, telemetry, identity matching, account or automatic file upload. The only requested remote input is the explicitly selected local RTSP source. Frames and the optional reference are processed in memory. The last frame stays visible on Stop. Close the window to clear the view.

* The display hides the stream address. The program accepts only direct private IPv4 RTSP URLs. Use a dedicated read-only account and an isolated trusted network. Plain RTSP can expose credentials and video. Avoid clipboard history for secrets. Never include an address with credentials in a report, issue or repository. Backend diagnostics outside the app may contain details. This input validation does not sandbox codecs or enforce an operating system network policy.
* Reports contain elapsed times, settings and numeric events. They exclude video, images, file paths and camera addresses. The CLI's explicit --annotated option creates an image and should be treated as sensitive.
* Camera adapters and codecs run locally. Keep dependencies up to date. Avoid untrusted files and streams. The loader limits still-image size and checks the bundled ONNX digest. A digest in source can detect accidental corruption, but cannot authenticate a malicious replacement of both code and weights.
* The application does not load pickle files, partner checkpoints or downloaded code. No privileged installation or background service is required. Stop a feed before reconnecting. If a stream stalls, allow the capture timeout, then reopen manually.

## Checks and boundaries

Run python -m unittest discover -s tests -v in the application environment. The 22 tests exercise detection, false-alarm controls, health, timing, motion zones, input handling, private stream validation, camera release, credential omission on simulated failures, export and integrity checks. Device calls in the camera tests are simulated. No live feed is required. For release checks also run python -m pip check and review current vulnerability advisories for every wheel and native component. Tests cannot establish the absence of every vulnerability.

Report a concern privately to the repository maintainer. Exclude footage and replace sensitive values with fictitious examples.
