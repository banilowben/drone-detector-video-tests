# Drone Detector Video Tests

Compare pretrained visual drone detectors on the same prerecorded footage.
The intended application is an iPhone or ground camera watching the sky around
a house. The desktop viewer uses interchangeable RGB detectors; accuracy ranking still
requires labeled video evaluation.

## Included models

| Model ID | Architecture | Weight size | Publisher-listed license |
| --- | --- | ---: | --- |
| `sapoepsilon-yolo11s` | YOLO11s | 19.16 MB | Apache-2.0 |
| `marie-yolo11n-best` | YOLO11n | 5.47 MB | AGPL-3.0 |
| `doguilmak-yolo11x` | YOLO11x | 114.38 MB | MIT |
| `iris-yolov8s` | YOLOv8s | 22.50 MB | CC-BY-NC-4.0; noncommercial |
| `tomsmail-yolov8n` | YOLOv8n | 12.35 MB | CC-BY-4.0 |
| `greatkoko-yolo11n` | YOLO11n | 5.47 MB | AGPL-3.0 |

These are six different trained checkpoints. Some share an architecture or
overlapping training data. All files are pinned to an immutable source commit
and checked with SHA-256 and byte counts. See [model sources](models/SOURCES.md)
for attribution, training data, label mapping and limitations.

## Setup

Use Python 3.10–3.12. From a clone of this private repository:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[inference]'
python run_models.py list
python run_models.py fetch sapoepsilon-yolo11s
python run_viewer.py
```

For catalog/downloader use without loading neural networks, `pip install -e .`
needs no inference dependencies. Listing the catalog never downloads weights.

`run_models.py` works directly from the source folder without installing the
package, and uses the same `models/weights/` folder as `run_viewer.py`, even when
launched from another working directory. To collect every model:

```sh
python3 run_models.py fetch --all
python3 run_models.py verify --all
```

Use the same Python interpreter for installation, downloading and the viewer.
The alternative `python -m drone_models ...` commands require the package to be
installed in that interpreter with `python -m pip install -e '.[inference]'`.

The six `.pt` files are also preserved as assets of the repository's private
[pretrained-models-v1 release](https://github.com/banilowben/drone-detector-video-tests/releases/tag/pretrained-models-v1).
Place downloaded assets in `models/weights/` and verify them with the same command.
The built-in downloader uses the pinned public originals and needs no GitHub token.
Checkpoint binaries, personal videos and run outputs are excluded from Git history.
The 15 curated test clips are tracked in the repository.

## Watch a video with predicted boxes

From the repository root, after installing the inference extra:

```sh
python3 run_viewer.py
```

If the selected checkpoint is missing, click **Download model** in the window.
It downloads and verifies that model, then loads the selected video. To fetch it
from a terminal instead:

```sh
python3 run_models.py fetch sapoepsilon-yolo11s
```

The desktop window shows the **untouched original video on the left** and
**model-predicted bounding boxes on the right**. It starts paused with the first
frame of `V_DRONE_040.mp4` and `sapoepsilon-yolo11s`.

- Choose any of the six models and 15 included clips from the dropdowns. A switch
  pauses playback and loads the new selection from its first frame.
- Click **Download model** once for each uncached model, or fetch all six with
  the command above. The button also repairs a corrupt cache. A verified cache
  is reused without another download.
- Use **Open video…** to choose another local recording.
- **Play/Pause**, **Next frame**, **Restart** and the timeline control playback.
- **Show predicted boxes** toggles the right-hand overlay while preserving the
  original frame. Boxes and confidence labels are predictions, not ground truth.
- Adjust confidence, input size and device. Settings reprocess a paused frame;
  larger inputs or models can make playback slower than the source frame rate.
- Click a video panel to focus it; **Space** toggles playback and **Right arrow**
  advances one frame. Text fields and dropdowns keep their normal key behavior.

Optional starting selections:

```sh
python3 run_viewer.py --model iris-yolov8s --video videos/ground_to_air/V_DRONE_103.mp4
python3 run_viewer.py --model marie-yolo11n-best --confidence 0.4 --device cpu
```

The default device is CPU. `auto` selects an available accelerator; `mps` and
`cuda:0` can be selected explicitly on compatible machines. Model loading,
decoding and inference run in a worker so the controls remain responsive.
Missing/corrupt weights or unsupported videos produce an error in the window.
Downloads run in the worker too. Switching the selection discards results from
the previous request; a download already underway can finish into the cache.
TLS verification remains enabled; the downloader supplements system trust with
the installed `certifi` CA bundle. Network errors retain their underlying reason.

The viewer needs a desktop Python installation with **Tkinter**. Check Tk support
with `python3 -m tkinter`; Pillow is included in the inference dependencies. The
viewer does not modify or save over input videos, and it does not play audio.

## Test videos

The repository includes **15 ground-camera RGB drone clips** in
[`videos/ground_to_air/`](videos/ground_to_air/), with the original bounding-box
annotation files, a source/license record and checksums. The collection has five
close, five medium and five distant examples: **4,656 frames, 155.2 seconds total,
640×512 at 30 FPS**. These are distinct source clips, not necessarily independent
flights. See the folder README and preview for selection details.

## Swap models in one place

```python
from drone_models import load_model

model = load_model("sapoepsilon-yolo11s")
# Change only the ID above to select another collected detector.

for result in model.predict(
    source="videos/ground_to_air/V_DRONE_040.mp4",
    imgsz=640,
    conf=0.25,
    iou=0.5,
    device="cpu",
    rect=False,
    stream=True,
    save=True,
):
    pass  # Consume the generator to process the whole video.
```

The loader verifies the checkpoint's hash, detection task and expected drone
classes. Missing weights produce a fetch instruction; loading does not silently
substitute a generic pretrained COCO detector. Tom Smail's two source classes
(`quadcopter`, `fixed-wing`) both represent drones; inspect the returned class
metadata when converting detections to common comparison results.

## Verification and comparison

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

[COMPATIBILITY.json](models/COMPATIBILITY.json) records the actual installed
package versions and six successful CPU load/synthetic-image prediction checks.
Those checks establish compatibility, not detection accuracy or representative
speed. No prerecorded footage has been benchmarked yet.

For the later video comparison, hold video frames, image size, device and
thresholds constant. Use ground-truth annotations to measure misses and false
positives; raw detection counts and confidence scores do not determine the best
model. Include birds and empty sky as well as drone clips.

## Reproducing the weight release

The `Collect verified pretrained models` GitHub Actions workflow tests the
integrity code, fetches all pinned checkpoints, checks `models/SHA256SUMS`, and
uploads the verified files as private repository release assets. It runs when
the catalog or collection workflow changes and can be launched manually.
Catalog updates must use a new release tag; the workflow refuses to overwrite
an existing collection with a different registry.

Publisher-listed weight licenses, source dataset terms, and Ultralytics runtime
licensing are documented separately. This repository does not relicense the
third-party weights.
