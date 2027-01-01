# MedMLX for 3D Slicer

Run MedMLX segmentation models inside 3D Slicer on Apple Silicon (macOS 14+, 3D Slicer 5.10+). Open the **MedMLX** module under **Modules > Segmentation > MedMLX**, choose a model and volume, and click **Run** to import the predicted mask as a segmentation aligned with the volume and its parent transform.

![MedMLX module in 3D Slicer](https://raw.githubusercontent.com/MedMLX/SlicerMedMLX/main/Screenshots/Screenshot01.png)

## Install

Requires an Apple Silicon Mac running macOS 14 or newer, 3D Slicer 5.10 or newer, and about 10 GB of free disk space for the private install and initial model weights.

### From the Slicer Extensions Manager

Once listed in the 3D Slicer Extensions Index:

1. Open **View > Extension Manager**, search for **MedMLX**, and install the extension.
2. Restart 3D Slicer.
3. Open **Modules > Segmentation > MedMLX** and click **Install MedMLX**.

### Manual install

1. Download the repository ZIP or clone `https://github.com/MedMLX/SlicerMedMLX`.
2. In Slicer, open **Edit > Application Settings > Modules > Additional module paths**, add the `MedMLX` subfolder, and restart Slicer.
3. Open **Modules > Segmentation > MedMLX** and click **Install MedMLX**.

### What setup installs

First-time setup installs a private Python 3.13 environment and `medmlx[segment,mcp]` in `~/Library/Application Support/MedMLX/Slicer`. Slicer's Python, your shell, and any other MedMLX installs stay untouched. Most models download their weights on first run; weights are cached in `~/.cache/huggingface` and `~/.cache/medmlx`, and server configuration and token live in `~/.config/medmlx`.

If MedMLX is already installed with `uv tool install --python 3.13 "medmlx[segment,mcp]"`, the module uses it. A server already running with `medmlx serve --http` is reused.

## Quick start

1. Open **Modules > Sample Data** and load **CTACardio** (or load **MRHead** to try an MRI model such as SynthSeg).
2. Open **Modules > Segmentation > MedMLX**. The module selects the volume shown in the red slice view.
3. Choose **TotalSegmentator**. It runs in fast 3 mm mode by default; enter `{"mode": "standard"}` in **Options** for 1.5 mm resolution.
4. Click **Run**.
5. Click **Show 3D** to build and view the 3D surfaces.

## Use

1. Load a volume. Single-input models default to the volume in the red slice view.
2. Choose a **Model**. Unchecked, the list shows current human segmentation models; check **All** to include superseded and non-human models.
3. Choose the modality, sequence, or phase under **Input** when prompted. For multi-image models, select a distinct volume for each acquisition. A 4-sequence BraTS model (`nnunet-brats2021`), for example, takes T1, T1ce, T2, and FLAIR. All input volumes must share the same parent transform; harden transforms first if needed.
4. Enter extra model arguments as JSON in **Options** when needed.
5. Click **Run**. Slicer stays responsive while the model runs; **Cancel** stops it.
6. Slicer imports the mask with the model's label names. To append segments to an existing segmentation, select it under **Output** before clicking **Run**. Click **Show 3D** to generate surface meshes.

If a model returns an empty mask, Slicer reports **No structures found** and leaves the scene unchanged.

### Model inputs

- **FleXray**, **FlexibleUNet**, and **SAM3**: FleXray takes a single radiograph, FlexibleUNet takes an RGB endoscopy frame, and SAM3 takes a single image with a prompt in **Options** (for example, `{"prompt": "surgical instrument"}`). Slicer imports the combined foreground mask on the original image grid.
- **BioMedParse**: Enter a text prompt and set the modality in **Options** (for example, `{"modality": "ct", "ct_site": "abdomen"}` for an abdominal CT).
- **MedSAM2** and **nnInteractive**: Require prompt options in **Options**.
- **nnU-Net**: For a local single-channel model, select the volume and enter the model folder in **Weights path**. For multi-channel scans, choose the named model to see a selector for each acquisition. When Slicer reverses slice order while loading a NIfTI file, the module restores the original order for nnU-Net if all inputs still match that grid, reading the file header and exporting the current voxels (including edits).
- **MRSegmentator**: Uses local MLX weights for the 1.2 base model in `~/.cache/medmlx/mrsegmentator/1.2-base`. Set `weights_path` in **Options** to use another folder.
- **Use mirroring (slower)**: Appears when the selected model supports test-time mirroring and resets to unchecked whenever you switch models. Check it to average predictions on flipped copies of the scan; this can change the mask. If checked and the model reports no flips, the result message notes that the weights do not use mirroring. Entering `use_mirroring` in **Options** moves that setting to the checkbox when you finish editing.

## Updates, logs, privacy and removal

Open **MedMLX install** at the bottom of the module:

- **Check for updates** compares the installed MedMLX version with the latest release.
- **Logs** opens the folder with install and server logs.
- **Restart** restarts the local MedMLX server.
- **Uninstall** removes the private install in `~/Library/Application Support/MedMLX/Slicer`. Cached model weights remain in `~/.cache/huggingface` and `~/.cache/medmlx`, and server configuration remains in `~/.config/medmlx`.

The server started by the module stops when Slicer quits. Each run writes temporary volume exports and masks to a temporary folder under Slicer's temporary directory and removes that folder when the run completes, is cancelled, or the module closes.

Logs and screenshots can contain file paths, volume names, or patient metadata. Remove any identifying information before attaching them to bug reports.

## Development

- Checks: `uv run ruff check`, `uv run pyright`, `uv run pytest`.
- **Reload and Test** checks that NIfTI volumes and PNG frames preserve their alignment through export and mask import, including under a parent transform.
- Set `MEDMLX_SLICER_HOME` to move the private install directory when testing a clean install.

## Citation and license

Sandoval J, Sandoval A Jr, Saleem A. MedMLX: On-Device Medical Imaging AI for Apple Silicon. *medRxiv*. 2026. [doi:10.64898/2026.10.28.26366762](https://www.medrxiv.org/content/10.64898/2026.10.28.26366762v1) · [Citation file](https://github.com/MedMLX/medmlx/blob/main/CITATION.cff)

This extension's source code is licensed under [Apache-2.0](https://github.com/MedMLX/SlicerMedMLX/blob/main/LICENSE). Model runtimes and weights retain their own terms; see [third-party notices](https://github.com/MedMLX/SlicerMedMLX/blob/main/THIRD_PARTY_NOTICES.md).
MedMLX is research software and is not a medical device. Model outputs require human review.
