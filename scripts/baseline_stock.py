#!/usr/bin/env python3
"""Evaluate a stock COCO-pretrained YOLO model on auto_rickshaw ground-truth boxes."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute intersection-over-union for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def load_gt_boxes(
    label_path: Path,
    img_width: int,
    img_height: int,
    target_class_id: int,
) -> list[tuple[float, float, float, float]]:
    """Load target-class YOLO boxes from label_path as pixel [x1, y1, x2, y2]."""
    if not label_path.is_file():
        return []
    boxes: list[tuple[float, float, float, float]] = []
    for raw_line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cid = int(parts[0])
            cx, cy, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        if cid != target_class_id:
            continue
        x1 = (cx - w / 2.0) * img_width
        y1 = (cy - h / 2.0) * img_height
        x2 = (cx + w / 2.0) * img_width
        y2 = (cy + h / 2.0) * img_height
        boxes.append((x1, y1, x2, y2))
    return boxes


def select_evenly_spaced(items: list[Path], count: int) -> list[Path]:
    """Select up to `count` evenly spaced items from a sorted list."""
    if len(items) <= count:
        return list(items)
    if count <= 0:
        return []
    step = (len(items) - 1) / float(count - 1) if count > 1 else 0.0
    indices = sorted({round(i * step) for i in range(count)})
    return [items[i] for i in indices]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure what COCO labels a stock YOLO model assigns to ground-truth auto_rickshaw boxes."
    )
    parser.add_argument("--images", type=Path, required=True, help="Test images directory.")
    parser.add_argument("--labels", type=Path, required=True, help="Test labels directory.")
    parser.add_argument("--model", type=str, default="yolo11s.pt", help="Stock COCO model weights (default: yolo11s.pt).")
    parser.add_argument("--out", type=Path, default=Path("results"), help="Results directory (default: results).")
    parser.add_argument("--conf", type=float, default=0.25, help="Prediction confidence threshold (default: 0.25).")
    parser.add_argument("--iou-thresh", type=float, default=0.5, help="GT-to-prediction IoU threshold (default: 0.5).")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size (default: 640).")
    parser.add_argument("--rickshaw-class-id", type=int, default=0, help="Class ID for auto_rickshaw (default: 0).")
    parser.add_argument("--samples", type=int, default=12, help="Number of annotated sample images to save (default: 12).")
    args = parser.parse_args()

    images_dir = args.images.resolve()
    labels_dir = args.labels.resolve()
    out_dir = args.out.resolve()
    samples_dir = out_dir / "baseline_samples"

    if not images_dir.is_dir():
        print(f"Error: images directory does not exist: {images_dir}", file=sys.stderr)
        return 1
    if not labels_dir.is_dir():
        print(f"Error: labels directory does not exist: {labels_dir}", file=sys.stderr)
        return 1

    test_images = sorted(
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not test_images:
        print(f"Error: no images found in {images_dir}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    samples_dir.mkdir(parents=True, exist_ok=True)

    sample_set = set(select_evenly_spaced(test_images, args.samples))
    model = YOLO(args.model)

    rows: list[dict[str, object]] = []
    label_counts: Counter[str] = Counter()

    for img_path in test_images:
        results = model.predict(source=str(img_path), conf=args.conf, imgsz=args.imgsz, verbose=False)
        result = results[0]
        orig_h, orig_w = result.orig_shape

        pred_boxes: list[tuple[tuple[float, float, float, float], str, float]] = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy_list = result.boxes.xyxy.cpu().tolist()
            cls_list = result.boxes.cls.cpu().tolist()
            conf_list = result.boxes.conf.cpu().tolist()
            for box_coords, cls_idx, pred_conf in zip(xyxy_list, cls_list, conf_list):
                coco_name = str(model.names[int(cls_idx)])
                pred_boxes.append(
                    ((box_coords[0], box_coords[1], box_coords[2], box_coords[3]), coco_name, float(pred_conf))
                )

        label_path = labels_dir / f"{img_path.stem}.txt"
        gt_boxes = load_gt_boxes(label_path, orig_w, orig_h, args.rickshaw_class_id)

        for gt_idx, gt_box in enumerate(gt_boxes):
            best_iou = 0.0
            best_label = "missed"
            best_conf = 0.0

            for pred_box, coco_name, pred_conf in pred_boxes:
                iou = compute_iou(gt_box, pred_box)
                if iou > best_iou:
                    best_iou = iou
                    if iou >= args.iou_thresh:
                        best_label = coco_name
                        best_conf = pred_conf

            if best_iou < args.iou_thresh:
                best_label = "missed"
                best_conf = 0.0

            label_counts[best_label] += 1
            rows.append(
                {
                    "image": img_path.name,
                    "gt_index": gt_idx,
                    "gt_x1": round(gt_box[0], 2),
                    "gt_y1": round(gt_box[1], 2),
                    "gt_x2": round(gt_box[2], 2),
                    "gt_y2": round(gt_box[3], 2),
                    "matched_coco_label": best_label,
                    "best_iou": round(best_iou, 4),
                    "pred_conf": round(best_conf, 4),
                }
            )

        if img_path in sample_set:
            plotted_bgr = result.plot()
            plotted_rgb = plotted_bgr[:, :, ::-1]
            Image.fromarray(plotted_rgb).save(samples_dir / img_path.name)

    csv_path = out_dir / "baseline_rickshaw_labels.csv"
    fieldnames = [
        "image",
        "gt_index",
        "gt_x1",
        "gt_y1",
        "gt_x2",
        "gt_y2",
        "matched_coco_label",
        "best_iou",
        "pred_conf",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total_gt = len(rows)
    print(f"=== Stock Baseline ({args.model}) on {len(test_images)} Test Images ===")
    print(f"Total ground-truth auto_rickshaw boxes: {total_gt} (IoU >= {args.iou_thresh})")
    if total_gt > 0:
        print(f"{'COCO Label':<20} {'Count':>8} {'Share':>10}")
        print("-" * 40)
        for label_name, count in label_counts.most_common():
            pct = (count / total_gt) * 100.0
            print(f"{label_name:<20} {count:>8} {pct:>9.1f}%")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved {len(sample_set)} annotated samples to: {samples_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

