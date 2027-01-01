# MedMLX for 3D Slicer tutorial

Segment a CT, parcellate a brain MRI, outline structures with clicks, register two scans and measure organs in 3D Slicer. Most examples use volumes from Slicer's **Sample Data** module.

1. [Segment a CT with TotalSegmentator](#1-segment-a-ct-with-totalsegmentator)
2. [Parcellate a brain MRI with SynthSeg](#2-parcellate-a-brain-mri-with-synthseg)
3. [Segment with points, boxes and scribbles](#3-segment-with-points-boxes-and-scribbles)
4. [Register, detect, measure and compare](#4-register-detect-measure-and-compare)
5. [Tips and troubleshooting](#5-tips-and-troubleshooting)

## Before you start

You need an Apple Silicon Mac with macOS 14 or newer, 3D Slicer 5.10 or newer and about 10 GB of free disk space.

1. [Install the extension](https://github.com/MedMLX/SlicerMedMLX#install).
2. Open **Modules > Segmentation > MedMLX** and click **Install MedMLX**.
3. To load a sample, choose **File > Download Sample Data** and click its thumbnail.

To find a model, type its name in the search box or filter by task and modality. A badge shows whether its weights are on this Mac. If they are missing, click **Download weights**, or let the first run download them.

## 1. Segment a CT with TotalSegmentator

1. Load **CTACardio** from Sample Data.
2. Open **Modules > Segmentation > MedMLX**. The input defaults to the volume in the red slice view.
3. Search for **TotalSegmentator** and select it.
4. Choose a **Mode**:
   - `fast` segments at 3 mm.
   - `standard` segments at 1.5 mm. It gives finer boundaries, takes longer and downloads more weights.
5. Click **Run**.
6. Scroll through the slice views to check the boundaries, then click **Show 3D**.

Segments carry the model's structure names and use anatomical colors. CTACardio covers the chest and upper abdomen, so the result has fewer than the model's 117 structures. In `fast` mode it has 88.

To segment only a few structures, enter their names in **ROI subset**, for example `liver, spleen, kidney_left`. TotalSegmentator finds them at low resolution and crops the scan around them. **Classes** also limits the output, but it segments the whole scan first. Use one or the other.

To add the result to an existing segmentation, select it under **Output**. Check **Replace existing segments** when you rerun a model, so the new segments replace those with the same names.

## 2. Parcellate a brain MRI with SynthSeg

1. Load **MRHead** from Sample Data.
2. In **MedMLX**, search for **SynthSeg** and select it. Leave **Parcellation** checked to divide the cortex into Desikan-Killiany regions.
3. Click **Run**.
4. Check the segmentation in the slice views, especially along the cortex and around the ventricles.
5. Open the **Data** module and find the two new tables. Click the eye icon beside a table to show it.

| Table | Contents |
| --- | --- |
| Volumes (`volumes.csv`) | Total intracranial volume and the volume of each region, in mm³ |
| QC scores (`qc.csv`) | Eight regional quality scores from 0 to 1. Higher is better. |

Inspect any region with a low QC score before using its volume. SynthSeg segments on a 1 mm grid, so its voxels are not the same size as the MRHead voxels. Slicer places the segmentation at the matching position.

For a low-quality clinical scan, try **Robust**. To segment a head CT, choose **CT** under **Input**.

## 3. Segment with points, boxes and scribbles

nnInteractive and MedSAM2 outline the object you point to. The **Interactive prompts** panel appears when you select either one.

| Control | Use |
| --- | --- |
| **+ Point** | Click inside the object. |
| **− Point** | Click an area to leave out. |
| **Box ROI** | Draw a box around the object. |
| **Use current slice** | Set the slice for MedSAM2 prompts to the one in the red view. |
| **Start live session** | Load the model once and keep it loaded between prompts. |
| **Auto-run on click** | Update the mask after each new prompt. |
| **Reset prompts** | Clear the prompts and start another object. |

### nnInteractive: click on an organ

1. Load **CTACardio** and select **nnInteractive**.
2. Click **Start live session** and check **Auto-run on click**.
3. Scroll the red view to about S −95 mm, where both kidneys are visible.
4. Click **+ Point**, then click the middle of the left kidney, on the right side of the image. One point segments the kidney in 3D.
5. Scroll through the result. Add **+ Point** where the mask misses tissue and **− Point** where it spills over.
6. Click **Reset prompts** to start another structure, or **End live session** to unload the model.

If a click selects only a small area, add more points or draw a box. nnInteractive uses boxes on a single slice and takes the slice in the red view.

The nnInteractive weights are licensed for [non-commercial use](https://creativecommons.org/licenses/by-nc-sa/4.0/).

### MedSAM2: box a lesion

The default MedSAM2 weights are trained on CT lesions.

1. Load **CTLiver** and scroll the red view to about S 413 mm. The dark area in the liver is a large tumor.
2. Select **MedSAM2**. Set **HU window** to `-160, 240` and **Propagation** to `both`.
3. Click **Use current slice**, then **Box ROI**, and draw a tight box around the tumor.
4. Click **Run**. MedSAM2 segments the boxed slice and follows the tumor through the slices above and below it.
5. Check the first and last slices of the mask. If it continues into normal tissue, trim it in the Segment Editor.

Keep all MedSAM2 points and boxes on one slice. Use the red view in axial orientation for CTs acquired as axial slices.

### Segment Editor

The **MedMLX** effect writes its result to the segmentation you are editing.

1. Open **Modules > Segment Editor**. Choose a segmentation and source volume, then add or select a segment.
2. Select the **MedMLX** effect and choose **nnInteractive** or **MedSAM2**.
3. Add points or a box. With nnInteractive, you can also use **+ Scribble** and **− Scribble** to draw areas to include or exclude, or check **Start from the selected segment** to refine an existing mask.
4. Click **Predict**. Add more prompts to refine the selected segment.
5. Finish with Slicer's other effects, such as **Paint**, **Erase**, **Smoothing** or **Islands**.

The effect can also run an automatic model such as TotalSegmentator and add its structures to the open segmentation.

## 4. Register, detect, measure and compare

### Register two scans

uniGradICON aligns two scans of the same modality. multiGradICON also aligns CT with MRI.

1. Load **MRBrainTumor1** and **MRBrainTumor2** from Sample Data.
2. Select **uniGradICON**. Set **Moving** to MRBrainTumor1 and **Fixed** to MRBrainTumor2.
3. Set **Moving modality** and **Fixed modality** to `mri`.
4. Click **Run**. Slicer imports the warped MRBrainTumor1 volume and a grid transform.
5. Show MRBrainTumor2 in the background and the warped volume in the foreground. Fade between them to check the ventricles and the edge of the brain.

To carry a segmentation from the moving scan to the fixed scan, select it under **Moving mask** before you click **Run**.

### Detect lung nodules

1. Load **CTChest** from Sample Data.
2. Select the lung nodule detector (`lung-nodule`) and click **Run**.
3. Open the **Markups** module. Each candidate has a labeled point with its score and a box around it. Select a point in the list to jump to it.

The detector finds candidates and does not classify them as benign or malignant. Review every box, including those with high scores. A CT with no candidates adds no Markups.

### Measure organ volumes

1. Load **CTLiver** from Sample Data.
2. Select **measure** and choose a **Preset**, such as `liver`.
3. Click **Run**. Slicer imports the mask and a table of volumes, diameters and intensity statistics. Click **Show table** or **Show report** in the result summary.
4. Check the mask before using the numbers. An organ cut off at the edge of the scan has an incomplete volume.

| Preset | Scan | Optional input |
| --- | --- | --- |
| `liver`, `spleen` | CT | |
| `kidneys` | CT | **Height (cm)** for height-adjusted kidney volume |
| `prostate` | MRI | **PSA** in ng/mL for PSA density |
| `hemorrhage` | Head CT | |
| `effusion` | Chest CT | |

To measure a segmentation you already have, clear **Preset** and select it under **Existing mask**.

### Compare two scans of one patient

Sample Data has no suitable pair for this step, so use a baseline and a follow-up CT of the same patient and body region.

1. Load both scans and select **compare-scans**.
2. Set **Baseline** to the earlier scan and **Follow-up** to the later one.
3. Choose a **Preset**, such as `liver`, and click **Run**. Slicer imports a mask for each scan and a table of volume changes.

To follow individual liver tumors:

1. Clear **Preset** and enter `{"model_id": "nnunet-liver"}` under **Advanced options**.
2. Set **Lesions** to `cancer` and **Modality** to `ct`, then click **Run**.

Slicer also imports the baseline scan aligned to the follow-up and a lesion table. The table marks each lesion as matched, new, resolved, split or merged. Check the alignment over the follow-up scan before relying on the matches.

## 5. Tips and troubleshooting

### Macs with 16 to 32 GB of memory

- Start with `fast` mode for TotalSegmentator and the measurement presets.
- For a large scan, draw a Markups ROI and select it under **Crop to ROI**. Leave a margin around the anatomy, because models use the surrounding tissue for context.
- Close other large applications. MedMLX runs one model at a time, so end a live session before starting another model.
- `fast-fp16` under **Precision** can reduce memory for some models, such as SIAM. It does not reduce memory for every model and can slightly change the mask.
- Compare the model's [listed peak memory](https://github.com/MedMLX/medmlx/blob/main/docs/models.md) with your Mac. Leave room for Slicer and macOS.

### Models that take several scans

- Select a different volume for each input. `nnunet-brats2021`, for example, takes T1, T1ce, T2 and FLAIR.
- Put all inputs under the same parent transform. If they differ, right-click the transform column in the **Data** module and choose **Harden transform** for each volume.
- Resample the scans to one grid if the model requires it. Use **Resample Scalar/Vector/DWI Volume** and choose one scan as the reference.
- For your own nnU-Net model, select **nnunet**, set its model folder and click **+ Add channel** for each extra input. Use the channel order from training.

### PET/CT

`nnunet-autopet` and `nnunet-autopet2023` need PET in SUV. Slicer may load DICOM PET in Bq/mL, and MedMLX warns you when the values look too high for SUV. Convert the series in Terminal, then load the new file:

```sh
medmlx convert-dicom pet-dicom pet-suv.nii.gz
```

This command needs a [MedMLX command-line install](https://github.com/MedMLX/medmlx#install) with the `dicom` extra. The CT and PET must share one grid.

### Use your own MedMLX server

The module connects to a server already running on port 8766 of the same Mac:

```sh
medmlx serve --http --root "$HOME/medmlx-work"
```

Add `--restrict-root` to block paths outside that folder. The module then keeps its temporary files in `.medmlx-slicer-tmp` inside the folder. Create the folder before you start the server.

### Common problems

| Problem | What to try |
| --- | --- |
| **No structures found** | Check that the model matches the scan's modality and body region. |
| A model is missing from the list | Clear the search box and filters. Check **All** to include superseded and animal models. |
| MedMLX reports that it is busy | Wait for the other run to finish, or end the live session. |
| A 2D model rejects the image | Load a single image with 8-bit or 16-bit pixels. |
| Setup or a run fails | Open **MedMLX install > Logs**. Click **Restart** to restart the server. |

### Privacy and research use

Scans are processed on your Mac. MedMLX uses the network to install, check for updates and download weights. Logs can contain file paths and volume names, so remove identifying information before sharing them.

MedMLX is research software and is not a medical device. Review every result before using it.
