# MedMLX for 3D Slicer

Run [MedMLX](https://medmlx.org) models in 3D Slicer on an Apple Silicon Mac. Scans are processed on your Mac, and results open in Slicer aligned with the input.

| Task | What you get |
| --- | --- |
| **Segmentation** of CT, MRI, PET/CT and 2D images | Named segments in anatomical colors, with standard terminology |
| **Interactive segmentation** with nnInteractive, MedSAM2, VISTA3D and SAM 3 | An object outlined from points, a box or scribbles |
| **Registration** with uniGradICON and multiGradICON | A warped volume, a transform and, if you choose one, a warped mask |
| **Lung nodule detection** | A scored point and a box for each candidate |
| **Volumetry and scan comparison** | Masks, tables and a text report |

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

**Install MedMLX** creates a private Python 3.13 environment with `medmlx[segment,vision,mcp]` in `~/Library/Application Support/MedMLX/Slicer`. Slicer's Python, your shell and other MedMLX installs stay untouched. Models download their weights on first use to `~/.cache/huggingface` and `~/.cache/medmlx`. Server configuration and its token are in `~/.config/medmlx`.

To use your own install, run `uv tool install --python 3.13 "medmlx[segment,vision,mcp]"`. The module also connects to a server already running with `medmlx serve --http`. It supports MedMLX 0.18 and warns about other versions.

## Tutorial

These steps use Slicer's sample scans. The [full tutorial](https://github.com/MedMLX/SlicerMedMLX/blob/main/docs/tutorial.md) also covers MedSAM2, registration, nodule detection, measurement and scan comparison.

### Segment a CT

1. Choose **File > Download Sample Data** and click **CTACardio**.
2. Open **Modules > Segmentation > MedMLX**. The input defaults to the volume in the red slice view.
3. Select **TotalSegmentator**. Leave **Mode** at `fast`, or choose `standard` for finer boundaries.
4. Click **Run**. The first run downloads the weights.
5. Scroll through the slices to check the boundaries, then click **Show 3D**.

### Outline an organ with clicks

1. With **CTACardio** loaded, select **nnInteractive** and click **Start live session**.
2. Click **+ Point**, then click inside an organ in a slice view. The segment appears after each click.
3. Add **+ Point** where the mask misses tissue and **− Point** where it spills over.
4. Click **Reset prompts** to outline another organ, or **End live session** to unload the model.

### Refine it in the Segment Editor

1. Open **Modules > Segment Editor**. Choose the segmentation and CTACardio as the source volume, then select a segment.
2. Select the **MedMLX** effect and choose **nnInteractive**.
3. Use **− Scribble** to drag over an area to leave out, or **+ Scribble** to add one.
4. Click **Predict**. The selected segment changes in place, and **Undo** restores it.

By default, Slicer removes overlapping voxels from other segments. To keep them, set **Modify other segments** to **Allow overlap** under **Masking**.

### Parcellate a brain MRI

1. Load **MRHead** from Sample Data.
2. In **MedMLX**, select **SynthSeg** and click **Run**.
3. Open the **Data** module to find the segmentation and the tables of region volumes and quality scores.

## Use

- **Find a model** by name, task or modality. Check **All** to include superseded and animal models. **Download weights** fetches them before the first run.
- **Output** adds segments to an existing segmentation. Check **Replace existing segments** to replace those with the same names.
- **Crop to ROI** limits a run to a Markups ROI, which also lowers memory use. Leave a margin around the anatomy.
- **Several inputs**: choose a different volume for each one. Channels of one scan need the same parent transform, so harden transforms first if they differ.
- **Advanced options** holds precision, mirroring and a JSON field for any other argument in the [model's documentation](https://github.com/MedMLX/medmlx/blob/main/docs/models.md).
- **Your own nnU-Net model**: select **nnunet**, choose its folder and click **+ Add channel** for each extra input, in the channel order from training.
- **PET** must be in SUV. The module warns when the values look like activity.

MedMLX runs one model at a time. End a live session before you start another model outside Slicer.

## Updates, logs, privacy and removal

Open **MedMLX install** at the bottom of the module:

- **Check for updates** compares the installed MedMLX version with the latest release.
- **Logs** opens the folder with install and server logs.
- **Restart** restarts the local MedMLX server.
- **Uninstall** removes the private install in `~/Library/Application Support/MedMLX/Slicer`. Cached model weights remain in `~/.cache/huggingface` and `~/.cache/medmlx`, and server configuration remains in `~/.config/medmlx`.

The server started by the module stops when Slicer quits. Each run writes temporary volume exports and masks to a temporary folder under Slicer's temporary directory and removes that folder when the run or live session ends.

Logs and screenshots can contain file paths, volume names, or patient metadata. Remove any identifying information before attaching them to bug reports.

## Development

- Checks: `uv run ruff check`, `uv run pyright`, `uv run pytest`.
- **Reload and Test** checks geometry, colors, cropping, tables, images and prompts on synthetic data. It needs no server.
- `scripts/verify_slicer_live.py` runs the same paths in Slicer, and real models with `--live`.
- Set `MEDMLX_SLICER_HOME` to move the private install directory when testing a clean install.

## Citation and license

Sandoval J, Sandoval A Jr, Saleem A. MedMLX: On-Device Medical Imaging AI for Apple Silicon. *medRxiv*. 2026. [doi:10.64898/2026.10.28.26366762](https://www.medrxiv.org/content/10.64898/2026.10.28.26366762v1) · [Citation file](https://github.com/MedMLX/medmlx/blob/main/CITATION.cff)

This extension's source code is licensed under [Apache-2.0](https://github.com/MedMLX/SlicerMedMLX/blob/main/LICENSE). Model runtimes and weights retain their own terms; see [third-party notices](https://github.com/MedMLX/SlicerMedMLX/blob/main/THIRD_PARTY_NOTICES.md).
MedMLX is research software and is not a medical device. Model outputs require human review.
