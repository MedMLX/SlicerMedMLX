# MedMLX for 3D Slicer

Run MedMLX segmentation models from 3D Slicer on an Apple silicon Mac. Pick a model,
pick the volume, click **Run**: the mask comes back as a segmentation on the volume's
own grid.

## Install

1. In Slicer open **Edit > Application Settings > Modules > Additional module paths**,
   add the `MedMLX` folder of this repository (`slicer-medmlx/MedMLX`) and restart Slicer.
2. Open **Modules > Segmentation > MedMLX** and click **Install MedMLX**.

The first install downloads about 1 GB and takes under a minute on a fast connection.
It puts its own Python 3.13 and MedMLX in `~/Library/Application Support/MedMLX/Slicer`
and changes nothing else on the Mac: Slicer's Python, your shell and any other MedMLX
install are left alone. Model weights download the first time each model runs.

The module needs an Apple silicon Mac with macOS 14 or newer and Slicer 5.10 or newer.
If MedMLX is already installed with `uv tool install medmlx`, the module uses it, and
a server already running with `medmlx serve --http` is reused.

## Use

1. Load a volume. The module picks the volume shown in the red slice view.
2. Choose a **Model**. Tick **All** to list benchmark and research models too.
   Models with more than one input (BraTS takes T1, T1ce, T2 and FLAIR) show one
   selector per image; models that take MRI or CT show an **Input** choice.
3. Optional: put extra model arguments in **Options** as JSON, for example
   `{"mode": "fast"}` for TotalSegmentator.
4. Click **Run**. Slicer stays responsive while the model runs; **Cancel** stops it.
5. The mask is imported with the model's label names. Choose an existing segmentation
   under **Output** to import into it. **Show 3D** builds the surfaces.

## Updates and removal

Open **MedMLX install** at the bottom of the module:

- **Check for updates** compares the installed MedMLX with the latest release.
- **Logs** opens the install and server logs.
- **Restart** restarts the local MedMLX server.
- **Uninstall** deletes the private install. Downloaded model weights stay in
  `~/.cache` (`huggingface` and `medmlx`), where other MedMLX installs share them.

The server the module starts stops when Slicer quits.

## Development

- Checks: `uv run ruff check`, `uv run pyright`, `uv run pytest`.
- The module has a self-test (**Reload and Test** in the module's Reload panel) that
  writes an oblique volume to NIfTI and checks the imported mask covers the same voxels.
- `MEDMLX_SLICER_HOME` moves the private install, for testing a clean install.

## License

Apache-2.0. See [LICENSE](LICENSE).
