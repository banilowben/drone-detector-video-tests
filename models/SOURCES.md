# Model sources and comparison notes

The registry pins actual third-party trained checkpoints, not generic COCO
initialization weights. All six downloaded files were checked against the
SHA-256 values and byte counts published in their Hugging Face Git LFS pointers.
Model-card claims below are publisher reports, not accuracy measurements made by
this project.

| ID | Architecture | Original checkpoint | Publisher-listed license | Training source |
| --- | --- | --- | --- | --- |
| `sapoepsilon-yolo11s` | YOLO11s | [best.pt](https://huggingface.co/sapoepsilon/yolov11s-drone-detector/commit/58897d6d6fadda9dfec979fd5dd7ad9040e73365) | Apache-2.0 | pathikg / Pawelczyk-Wojtyra; approximately 54k images reported |
| `marie-yolo11n-best` | YOLO11n | [train/weights/best.pt](https://huggingface.co/marie-kjelberg/drone-detector/commit/e4ecb9fd401de2c72130230e79c18ee5a4c367d5) | AGPL-3.0 | pathikg / Pawelczyk-Wojtyra; linked corpus approximately 54.1k |
| `doguilmak-yolo11x` | YOLO11x | [weight/best.pt](https://huggingface.co/doguilmak/Drone-Detection-YOLOv11x/commit/a23ffc781f5d1c44759f05f07f2da00f78f34fb7) | MIT | More than 1,000 training images and approximately 350 validation images |
| `iris-yolov8s` | YOLOv8s | [weights-exp-0cb41bb1.pt](https://huggingface.co/IRIS-Computer-Vision/YOLOv8s_EO_Drone_Detection/commit/2c0f4c7779d4bc34eea3dfcd5dfb61128197c2e6) | CC-BY-NC-4.0 | Approximately 1,000 validated annotations from 23 Anti-UAV sequences |
| `tomsmail-yolov8n` | YOLOv8n | [best.pt](https://huggingface.co/TomSmail/drone-yolo-v1/commit/a76fa3c8b60cb7861f8b3a90017340d1069afb9c) | CC-BY-4.0 | Reported 9k Seraphim quadcopter plus 9k Kaggle fixed-wing images |
| `greatkoko-yolo11n` | YOLO11n | [best.pt](https://huggingface.co/greatkoko/drone-detection-yolo11n/commit/35f760eab38818de47cebd661bb86e25de816d4b) | AGPL-3.0 | Seraphim 20k training subset; reported 3,756 validation and 8,348 test images |

Each model's `source_url` links its full model card. `source_revision` pins the
checkpoint upload; `download_url` never follows a mutable `main` branch.
Registry notes retain known limitations. The publication licenses are recorded
as the model publishers list them; this project does not relicense those weights.
The separate Ultralytics runtime has its own licensing terms.

## Checkpoint and label distinctions

- Marie's repository-root `yolo11n_drone.pt` is byte-identical to its `last.pt`.
  This collection uses the distinct training **best** checkpoint.
- Tom Smail's model has `quadcopter` and `fixed-wing` classes. Both represent
  drones for this project's common interface; the original class is retained.
- The other five model cards describe a single drone class. The loader checks
  checkpoint metadata instead of silently treating arbitrary class 0 as a drone.
- Several models use overlapping source datasets. They are different trained
  checkpoints, but not six independent sources of evidence.
- IRIS uses Anti-UAV training data. Evaluation on overlapping sequences would
  overstate its ability to generalize.

## Comparing the models later

Use the same video frames, image size, device, confidence threshold and NMS
settings for every model. Preserve original image coordinates. Record the model
ID, checkpoint hash, library versions and inference settings with each result.

Detection count and confidence do not establish which model is most accurate.
Ground-truth boxes are needed to measure misses, false positives and mAP.
Include bird/empty-sky footage, and separate whole recordings between development
and final testing. A synthetic-image load check only verifies compatibility.

## Deliberately outside the initial interchangeable set

Thermal-only models need a different sensor and are not comparable to an iPhone
RGB feed. Single-object trackers requiring an initial box do not perform the
same task as autonomous detectors. Repositories with no accessible trained
weights or no documented training provenance were not added. The experimental
Anzhc segmentation model is also excluded from the default detector set.
