# Ground-to-air drone test clips

15 original RGB clips from [Svanstrom et al.'s multi-sensor drone dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset), recorded by a ground-mounted camera viewing flying drones. Five clips were selected from each source distance category, covering F450, Hubsan H107D+ and Phantom 4 Pro drones. Some clips contain two drones.

**Quantity:** 15 MP4 files, 4,656 frames and 155.2 seconds total. All clips are 640×512 at 30 FPS. The videos occupy 2,996,846 bytes (about 3 MB), so the originals are stored directly in Git. No transcoding, trimming, prediction boxes or other overlays have been added.

![Midpoint frame from each selected original video](preview.jpg)

| Clip | Source distance category | Drone type(s) | Frames | Duration |
| --- | --- | --- | ---: | ---: |
| [V_DRONE_001](V_DRONE_001.mp4) | close | F450 | 301 | 10.033 s |
| [V_DRONE_005](V_DRONE_005.mp4) | close | F450, Hubsan H107D+ | 305 | 10.167 s |
| [V_DRONE_040](V_DRONE_040.mp4) | close | F450 | 311 | 10.367 s |
| [V_DRONE_054](V_DRONE_054.mp4) | close | Hubsan H107D+ | 301 | 10.033 s |
| [V_DRONE_075](V_DRONE_075.mp4) | close | F450 | 315 | 10.500 s |
| [V_DRONE_017](V_DRONE_017.mp4) | medium | F450 | 328 | 10.933 s |
| [V_DRONE_042](V_DRONE_042.mp4) | medium | Hubsan H107D+ | 303 | 10.100 s |
| [V_DRONE_097](V_DRONE_097.mp4) | medium | Hubsan H107D+ | 303 | 10.100 s |
| [V_DRONE_103](V_DRONE_103.mp4) | medium | Phantom 4 Pro | 321 | 10.700 s |
| [V_DRONE_106](V_DRONE_106.mp4) | medium | Phantom 4 Pro and F450 | 304 | 10.133 s |
| [V_DRONE_008](V_DRONE_008.mp4) | distant | F450 | 302 | 10.067 s |
| [V_DRONE_056](V_DRONE_056.mp4) | distant | Hubsan H107D+ | 305 | 10.167 s |
| [V_DRONE_069](V_DRONE_069.mp4) | distant | Phantom 4 Pro | 316 | 10.533 s |
| [V_DRONE_089](V_DRONE_089.mp4) | distant | F450 | 325 | 10.833 s |
| [V_DRONE_114](V_DRONE_114.mp4) | distant | Phantom 4 Pro | 316 | 10.533 s |

## Ground truth

`annotations/` contains all 15 original matching `V_DRONE_*_LABELS.mat` files. These are supplied manual bounding-box annotations, not detector outputs. They use MATLAB Computer Vision Toolbox `groundTruth` MCOS objects; a generic `scipy.io.loadmat` call does not directly turn them into per-frame boxes. The [source's label-reading instructions](https://github.com/DroneDetectionThesis/Drone-detection-dataset#reading-the-labels-in-python-no-matlab-required) describe a Python decoder. This collection preserves the native annotation files without conversion.

## Provenance and reuse

- Source repository: `DroneDetectionThesis/Drone-detection-dataset`.
- Immutable source commit: `442d0c6750708cc221636f7a1fd31cbd8cb0aeb8`.
- Original files: `Data/Video_V/`; root-level annotated demonstration videos were excluded.
- Source paper: [A dataset for multi-sensor drone detection](https://doi.org/10.1016/j.dib.2021.107521), Fredrik Svanstrom, Fernando Alonso-Fernandez and Cristofer Englund, 2021.
- Dataset license: **CC0-1.0**. The source license is included as [CC0_LICENSE.txt](CC0_LICENSE.txt).
- Distance categories and drone types come from the source's `Data/Video_dataset_description.xlsx`. They are source category labels, not new calibrated distance measurements.
- `manifest.json` records each exact source URL, original Git blob hash, SHA-256, byte count, local path and measured video properties.
- All frames were decoded and a midpoint frame was visually inspected from every clip. `SHA256SUMS` covers the 15 videos and their 15 label files.

Verify all original files from this folder:

```sh
shasum -a 256 -c SHA256SUMS
```

## Model testing

From the repository root, use a real clip path with any collected model:

```python
from drone_models import load_model
model = load_model("sapoepsilon-yolo11s")
for result in model.predict(
    source="videos/ground_to_air/V_DRONE_040.mp4",
    imgsz=640, conf=0.25, iou=0.5, rect=False,
    device="cpu", stream=True, save=True,
):
    pass
```

These are 15 distinct upstream video clips. The source divides recordings into short sequences and does not identify independent flights, so do not treat the clips as 15 independent recording sessions or split adjacent sequences between training and final testing. The scenes are daylight rural/airfield sky views; they do not cover all residential settings, weather or night conditions. Other models may share upstream training data, so this collection supports initial testing rather than a claim of unbiased accuracy ranking.
