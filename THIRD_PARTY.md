# Third-party components

This repository contains integration code, not vendored copies, for the
following separately licensed projects: Apache TVM, PyTorch, torchvision,
Transformers, ONNX, ONNX Runtime, YOLOv5, NumPy, SciPy, pandas, Matplotlib,
Seaborn, and NVIDIA CUDA. Installations retain their upstream licenses.

`patches/orion-v100-runtime.patch` is a compatibility patch for an external
runtime snapshot. The snapshot itself is not redistributed. Import only a
source tree that you are licensed to use, at the fixed commit recorded by
`scripts/bootstrap/import_orion.py`, and retain its upstream license.
The pinned Orion commit is `20f9469764fb96d94ce23a8e70615196e9ce4ba1`.

The CoSTM Orion integration references and adapts that separately obtained
Orion implementation. The patch and launcher code in this artifact do not
change ownership or licensing of the upstream implementation.

The `bless` mechanism in this artifact was designed with reference to the BLESS
system. It is a mechanism-level, BLESS-inspired implementation on the shared
CoSTM experiment substrate, with CoSTM-specific HP and DDL protections
disabled. No official BLESS source code is vendored, and this artifact does not
claim that its implementation is the authors' original release.

The BLESS design reference is *Improving GPU Sharing Performance through
Adaptive Bubbleless Spatial-Temporal Sharing*, EuroSys 2025,
`doi:10.1145/3689031.3696070`. Author and affiliation metadata is intentionally
omitted from this double-blind artifact.

Names of comparison methods in source and figure data identify algorithms,
not authors or affiliations. No third-party model weights or datasets are
included; all model graphs use deterministic random initialization.
