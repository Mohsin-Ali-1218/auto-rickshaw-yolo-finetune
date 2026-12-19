# Fine-Tuning YOLO to Detect Auto-Rickshaws

Stock COCO-pretrained object detectors have no classes for motorised auto-rickshaws or pedal-powered rickshaws, so they routinely misclassify them as motorcycles, cars, bicycles, or trucks—or miss them altogether. This project fine-tunes an Ultralytics YOLO detector (`yolo11s.pt`) on the **Auto-RickshawImageBD** dataset to tell motorised auto-rickshaws (`auto_rickshaw`) apart from pedal rickshaws (`non_auto_rickshaw`) under Bangladeshi road conditions, with reproducible data checks, polygon-to-box label normalization, deterministic splits, a stock-model baseline, and held-out test evaluation on Google Colab.

## Dataset

- **Dataset:** Auto-RickshawImageBD (Mendeley Data, CC BY 4.0)
- **Size & format:** 1,331 images with YOLO-format bounding-box annotations across two classes (`0: auto_rickshaw` for motorised auto-rickshaws, `1: non_auto_rickshaw` for pedal-powered rickshaws), provided without a pre-defined train/val/test split.
- **Citation:** Roy, D.; Das, S.; Singha, N.; Shakil, F.; Ashik, A.; Joarder, A.; Ibrahim, M. (2025), "Auto-RickshawImageBD: An Image Dataset for Auto-Rickshaw Detection", Mendeley Data, V1, `doi:10.17632/bg6wvvhsjh.1`, CC BY 4.0.
- **Related work:** arXiv:2510.26154 addresses auto-rickshaw detection on an expanded 1,730-image set, so its reported metrics are not directly comparable to the 1,331-image Mendeley Data V1 release used here.

## Data preparation notes

- The dataset contains 1,331 images and 1,331 label files; 140 label files are empty and are kept as background images.
- 142 label lines across 79 files were 4-corner polygons (9 values) instead of 5-value boxes; `scripts/fix_polygon_labels.py` converted them to their enclosing axis-aligned bounding boxes clipped to `[0, 1]`, with 0 lines dropped.
- After conversion, the dataset contains 1,896 `auto_rickshaw` boxes (class `0`) and 694 `non_auto_rickshaw` boxes (class `1`).
- Some vehicles in the images are not annotated at all, so the model may be penalised during evaluation for correct detections; results should be read with that in mind.

## Method

1. **Label validation & class-ID check (`scripts/check_labels.py`):** Verifies image/label pairing, 5-column YOLO format, normalized `[0, 1]` coordinates, and class IDs; remaps class IDs only if they start at `1` instead of `0`.
2. **Polygon-to-box conversion (`scripts/fix_polygon_labels.py`):** Converts polygon annotation lines (6+ coordinates) into enclosing axis-aligned YOLO boxes while keeping 5-value lines and empty background files intact.
3. **Aspect-preserving resize (`scripts/resize_images.py`):** Scales images so the longest side is at most `1280` px while copying normalized YOLO labels unchanged, and caches the resized copy on Google Drive.
4. **Deterministic split (`scripts/make_split.py`):** Creates a 70% / 15% / 15% (`train` / `val` / `test`) split with `--seed 42`, logs split counts and test filenames, and warns if consecutive-frame filenames indicate potential near-duplicate leakage across splits.
5. **Fine-tuning (`notebooks/train_colab.ipynb`):** Trains `yolo11s.pt` for up to 50 epochs (`imgsz=640`, `batch=16`, `patience=15`) on a Colab T4 GPU with checkpoints stored on Google Drive, then evaluates once on the held-out `test` split.

## Baseline (stock model)

`scripts/baseline_stock.py` runs stock COCO-pretrained `yolo11s.pt` on the held-out test split and matches each ground-truth `auto_rickshaw` box to the highest-IoU COCO prediction (`IoU >= 0.5`). Results are written to `results/baseline_rickshaw_labels.csv` alongside 12 annotated images in `results/baseline_samples/`.

> **TODO:** Populate the breakdown below after running the Colab baseline cell:
>
> - `motorcycle`: _TODO_%
> - `car`: _TODO_%
> - `truck`: _TODO_%
> - `missed`: _TODO_%

## Results

> **TODO:** Fill in metrics from `results/test_metrics.csv` / `results/test_metrics.json` after running Colab evaluation (`split="test"`).

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| `all` | TODO | TODO | TODO | TODO |
| `auto_rickshaw` | TODO | TODO | TODO | TODO |
| `non_auto_rickshaw` | TODO | TODO | TODO | TODO |

Generated artifacts (`results/confusion_matrix.png`, PR curve, and sample predictions in `results/finetuned_samples/`) will be saved back to Google Drive at the end of the Colab run.

## Failure cases

After evaluation, the notebook identifies the 6 highest-error test images (missed ground-truth boxes and false positives), overlays green ground-truth boxes alongside model predictions, and saves them to `results/failures/` for qualitative error analysis.

> **TODO:** Summarize recurring failure modes (e.g., severe occlusion, motion blur, low-light glare, distant small rickshaws) after inspecting `results/failures/`.

## How to reproduce on Colab

1. Open [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) in Google Colab with a **T4 GPU** runtime.
2. Mount Google Drive (`DRIVE_ROOT = /content/drive/MyDrive/auto-rickshaw-yolo-finetune`).
3. Set `DATASET_URL` to the Auto-RickshawImageBD ZIP URL (or place `Auto-RickshawImageBD.zip` inside `DRIVE_ROOT`).
4. Run the cells in order (`a` through `k`, including `d2`): validate labels, convert polygon labels to boxes, cache the 1280 px resized copy on Drive, create the `seed=42` split, run the stock baseline, train (using the resume cell if disconnected), evaluate on `split="test"`, export sample/failure visualizations, and copy `results/` back to Drive.

## Inference API (planned)

A planned CPU-based inference API (FastAPI + Pydantic + ONNX Runtime) will serve the trained auto-rickshaw detector without storing uploaded images on the server. All HTTP API design, status codes, error handling, and response formats are specified in [docs/API_GUIDELINES.md](docs/API_GUIDELINES.md).

## Limits

- Some vehicles in the images are not annotated at all, so the model may be penalised for correct detections (apparent false positives) when evaluated against the labels.
- Trained and evaluated on Bangladeshi road images only; not tested on footage from other countries or regions.
- Reflects a single training run (`seed=42`, one split) rather than multi-seed cross-validation; if the dataset contains consecutive video frames, random splitting can overestimate test accuracy.
- No real-time latency or production-readiness claims are made.

## License

This repository is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** because it builds on Ultralytics YOLO, which is released under AGPL-3.0. Fine-tuned model weights produced with this pipeline are also subject to **AGPL-3.0** (`LICENSE`). The Auto-RickshawImageBD dataset itself remains under **CC BY 4.0** per its original authors.
