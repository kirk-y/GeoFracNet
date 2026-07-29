# Environment Freeze

Use `requirements-lock.txt` for the minimal exact Python dependency set. The verified
server used Python 3.12.3, PyTorch 2.11.0 with CUDA 12.8, NumPy 2.4.3, and SciPy
1.17.1.

`runtime.json` records the operating system, GPU, CUDA, cuDNN, and driver metadata.
`server-pip-freeze.txt` is a forensic snapshot of the complete shared server virtual
environment; it includes packages unrelated to GeoFracNet and should not be used as
the default installation file.

For CPU-only verification, install the compatible CPU PyTorch wheel and expect small
floating-point differences near binary support thresholds. The bundled CPU expected
outputs define the inference regression reference.
