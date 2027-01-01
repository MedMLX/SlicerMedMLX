# Third-party notices

The source code in this repository is licensed under [Apache-2.0](LICENSE).

This extension does not vendor third-party packages, runtimes, or model weights. At runtime, it integrates with or downloads the following third-party software, each under its own license and terms:

- **3D Slicer** — Slicer License (BSD-style). This extension runs inside [3D Slicer](https://www.slicer.org/) and uses its Qt, VTK, CTK, MRML, and SimpleITK APIs.
- **MedMLX** — Apache-2.0 ([github.com/MedMLX/medmlx](https://github.com/MedMLX/medmlx)). Installed into a private environment on first use to run segmentation models and serve the local HTTP MCP endpoint.
- **uv** — Apache-2.0 / MIT ([github.com/astral-sh/uv](https://github.com/astral-sh/uv)). Downloaded on first use to install Python 3.13 and MedMLX inside the private environment.
- **Model runtimes and weights** — Model runtimes, checkpoints, tokenizers, and training datasets downloaded via MedMLX retain their own upstream licenses and dataset terms. Installing this extension or MedMLX does not relicense those materials. See [MedMLX third-party notices](https://github.com/MedMLX/medmlx/blob/main/THIRD_PARTY_NOTICES.md).
