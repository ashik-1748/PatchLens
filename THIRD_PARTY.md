# Third-party components

The proposed MIT license applies to original project code, generated examples and the included model. Dependency licenses remain with their authors. No course dataset, research PDF, third-party detector or partner checkpoint is distributed in the source tree.

* [NumPy](https://numpy.org/doc/stable/license.html) supplies array operations. Its wheel carries the NumPy BSD license and bundled library notices.
* [OpenCV Python headless](https://pypi.org/project/opencv-python-headless/) supplies video capture, filtering and inference. Its wrapper, OpenCV and bundled video codecs have distinct notices. Keep the wheel's LICENSE and LICENSE-3RD-PARTY texts with binary builds. Review FFmpeg distribution requirements before redistributing binaries.
* Python and Tcl/Tk provide the runtime and desktop widgets. Preserve their distribution licenses. [PyInstaller](https://pyinstaller.org/en/stable/license.html) is a build tool with a bootloader exception.
* PyTorch, ONNX and Pillow are used only to generate the trained model. No third-party training examples were included in the generated training set.

Source publication and binary distribution are different steps. Review the exact versions and native components in your distribution. These inventory notes do not constitute a license clearance.
