# Building the texture model

The included weights were trained with a CPU build of PyTorch 2.5.1, NumPy 1.26.4, Pillow 13.0.0 and ONNX 1.17.0 on Python 3.12. Training is optional. Keep training dependencies separate from the desktop environment. Use a maintained compatible PyTorch version for new work. Newer exporters may require onnxscript or an explicit legacy exporter setting.

From the project root, run the following in a dedicated environment.

~~~powershell
python -m pip install torch numpy Pillow onnx
python training/learn.py --seed 71 --steps 900 --out retrained.onnx
~~~

Each batch contains 12 generated scenes with a print and four without. Each print is random texture, never optimized against a camera or object detector. The script creates a soft label by averaging the pasted mask down to the model grid. Weighted binary cross entropy assigns four times the positive weight. AdamW starts at 0.003 and a cosine schedule ends at 0.0002. In total 14,400 training examples are drawn. Random seeds help repeat the procedure but different library builds can change weights.

The application loads only patchlens/texture.onnx. For a development build, verify your newly generated file, replace the model, update MODEL_SHA256 in detector.py using Get-FileHash and rerun tests plus benchmark.py. Never replace the model with a file of unknown origin.
