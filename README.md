# MedMLX for 3D Slicer

Run MedMLX segmentation models from 3D Slicer on an Apple Silicon Mac. The module
exports the selected volume, runs a model through a local MedMLX server, and imports
the resulting mask as a segmentation on the volume's own grid.

## Install

1. Install MedMLX and start the server:

   ```sh
   uv tool install "medmlx[segment,mcp]"
   medmlx serve --http --port 8766
   ```

2. In Slicer open **Edit > Application Settings > Modules > Additional module paths**,
   add the `MedMLX` folder of this repository (`slicer-medmlx/MedMLX`) and restart Slicer.
3. Open **Modules > Segmentation > MedMLX**.

The module needs Slicer 5.10 or newer (Python 3.12) and installs no Python packages.

## Use

1. Load a volume and select it as **Input volume**.
2. Choose a **Model**. **Refresh** lists the models installed on the server.
3. Optional: put extra runner arguments in **Arguments** as a JSON object, for example
   `{"mode": "fast"}` or `{"ct": true}` for `synthseg` on CT. `medmlx describe MODEL`
   lists the names.
4. Click **Run**. Slicer stays responsive; **Cancel** stops the job.
5. The mask is imported as a segmentation with the model's label names. Choose an existing
   segmentation under **Output** to import into it.

If the server is not running, the module runs `medmlx run` from your `PATH` (or the path
under **Server**, or `$MEDMLX_CLI`). Untick the fallback to require the server.

## Notes

- Do not start the server with `--restrict-root` unless Slicer's temporary folder is inside
  its root; Slicer exchanges NIfTI files through that folder.
- The module has a built-in self-test (**Reload and Test** in the module's Reload panel)
  that writes an oblique volume to NIfTI and checks the imported mask covers the same voxels.
- Development checks: `ruff check`, `pyright`, `pytest`.

## License

Apache-2.0. See [LICENSE](LICENSE).
