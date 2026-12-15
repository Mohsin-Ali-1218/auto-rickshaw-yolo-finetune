#!/usr/bin/env python3
"""Validate YOLO detection label files against an image directory and optionally remap class IDs."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def collect_files(root: Path, extensions: set[str]) -> tuple[dict[Path, Path], list[Path]]:
    """Return a map from relative stem to file path, plus any duplicate-stem collisions."""
    mapping: dict[Path, Path] = {}
    duplicates: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in extensions:
            continue
        if path.name.lower() == "classes.txt":
            continue
        rel_stem = path.relative_to(root).with_suffix("")
        if rel_stem in mapping:
            duplicates.append(path)
        else:
            mapping[rel_stem] = path
    return mapping, duplicates


def parse_remap(spec: str) -> dict[int, int]:
    """Parse a class ID remapping specification such as '1:0,2:1'."""
    mapping: dict[int, int] = {}
    for raw_pair in spec.split(","):
        pair = raw_pair.strip()
        if not pair:
            continue
        if ":" not in pair:
            raise ValueError(f"Invalid remap pair {pair!r}; expected old_id:new_id.")
        left, right = pair.split(":", 1)
        old_id = int(left.strip())
        new_id = int(right.strip())
        mapping[old_id] = new_id
    if not mapping:
        raise ValueError("Remap specification produced an empty mapping.")
    return mapping


def inspect_labels(
    images_dir: Path,
    labels_dir: Path,
) -> dict[str, object]:
    """Inspect image/label pairing, class IDs, line format, and bounding-box bounds."""
    images, dup_images = collect_files(images_dir, IMAGE_EXTENSIONS)
    labels, dup_labels = collect_files(labels_dir, {".txt"})

    image_stems = set(images.keys())
    label_stems = set(labels.keys())

    images_without_labels = sorted(image_stems - label_stems)
    labels_without_images = sorted(label_stems - image_stems)

    class_counts: Counter[int] = Counter()
    bad_line_count = 0
    bad_line_samples: list[str] = []
    out_of_bounds_count = 0
    out_of_bounds_samples: list[str] = []
    empty_label_files = 0

    for rel_stem in sorted(label_stems):
        label_path = labels[rel_stem]
        text = label_path.read_text(encoding="utf-8", errors="replace")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            empty_label_files += 1
            continue

        for line_no, raw_line in enumerate(text.splitlines(), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != 5:
                bad_line_count += 1
                if len(bad_line_samples) < 20:
                    bad_line_samples.append(f"{label_path}:{line_no}: expected 5 values, got {len(parts)} ({stripped!r})")
                continue

            try:
                class_id = int(parts[0])
                coords = [float(value) for value in parts[1:]]
            except ValueError:
                bad_line_count += 1
                if len(bad_line_samples) < 20:
                    bad_line_samples.append(f"{label_path}:{line_no}: non-numeric value ({stripped!r})")
                continue

            class_counts[class_id] += 1

            invalid_coords = [c for c in coords if not math.isfinite(c) or c < 0.0 or c > 1.0]
            if invalid_coords:
                out_of_bounds_count += 1
                if len(out_of_bounds_samples) < 20:
                    out_of_bounds_samples.append(f"{label_path}:{line_no}: coordinates outside [0, 1] ({stripped!r})")

    return {
        "images": images,
        "labels": labels,
        "dup_images": dup_images,
        "dup_labels": dup_labels,
        "images_without_labels": images_without_labels,
        "labels_without_images": labels_without_images,
        "empty_label_files": empty_label_files,
        "class_counts": class_counts,
        "bad_line_count": bad_line_count,
        "bad_line_samples": bad_line_samples,
        "out_of_bounds_count": out_of_bounds_count,
        "out_of_bounds_samples": out_of_bounds_samples,
    }


def write_remapped_labels(
    labels: dict[Path, Path],
    out_dir: Path,
    remap: dict[int, int],
) -> tuple[int, int, Counter[int]]:
    """Write remapped copies of label files into out_dir without touching originals."""
    files_written = 0
    boxes_remapped = 0
    unmapped_classes: Counter[int] = Counter()

    for rel_stem, src_path in sorted(labels.items()):
        dst_path = (out_dir / rel_stem).with_suffix(".txt")
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        text = src_path.read_text(encoding="utf-8", errors="replace")
        new_lines: list[str] = []
        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) == 5:
                try:
                    class_id = int(parts[0])
                    if class_id in remap:
                        parts[0] = str(remap[class_id])
                        boxes_remapped += 1
                    else:
                        unmapped_classes[class_id] += 1
                    new_lines.append(" ".join(parts))
                    continue
                except ValueError:
                    pass
            new_lines.append(stripped)

        output_text = ("\n".join(new_lines) + "\n") if new_lines else ""
        dst_path.write_text(output_text, encoding="utf-8")
        files_written += 1

    return files_written, boxes_remapped, unmapped_classes


def print_report(report: dict[str, object]) -> None:
    """Print a human-readable validation summary."""
    images: dict[Path, Path] = report["images"]  # type: ignore[assignment]
    labels: dict[Path, Path] = report["labels"]  # type: ignore[assignment]
    dup_images: list[Path] = report["dup_images"]  # type: ignore[assignment]
    dup_labels: list[Path] = report["dup_labels"]  # type: ignore[assignment]
    images_without_labels: list[Path] = report["images_without_labels"]  # type: ignore[assignment]
    labels_without_images: list[Path] = report["labels_without_images"]  # type: ignore[assignment]
    class_counts: Counter[int] = report["class_counts"]  # type: ignore[assignment]
    bad_line_count: int = report["bad_line_count"]  # type: ignore[assignment]
    bad_line_samples: list[str] = report["bad_line_samples"]  # type: ignore[assignment]
    out_of_bounds_count: int = report["out_of_bounds_count"]  # type: ignore[assignment]
    out_of_bounds_samples: list[str] = report["out_of_bounds_samples"]  # type: ignore[assignment]
    empty_label_files: int = report["empty_label_files"]  # type: ignore[assignment]

    print("=== YOLO Label Check Summary ===")
    print(f"Images found:               {len(images)}")
    print(f"Label files found:          {len(labels)}")
    print(f"Empty label files:          {empty_label_files}")
    print(f"Images without labels:      {len(images_without_labels)}")
    print(f"Labels without images:      {len(labels_without_images)}")
    if dup_images:
        print(f"Duplicate image stems:      {len(dup_images)}")
    if dup_labels:
        print(f"Duplicate label stems:      {len(dup_labels)}")

    found_ids = sorted(class_counts.keys())
    print(f"Class IDs found:            {found_ids}")
    if class_counts:
        print("Box count per class ID:")
        for cid in found_ids:
            print(f"  class {cid}: {class_counts[cid]}")
    else:
        print("Box count per class ID:     (none)")

    print(f"Malformed lines (!= 5 val): {bad_line_count}")
    for sample in bad_line_samples:
        print(f"  - {sample}")

    print(f"Coords outside [0, 1]:      {out_of_bounds_count}")
    for sample in out_of_bounds_samples:
        print(f"  - {sample}")

    if images_without_labels:
        preview = ", ".join(str(p) for p in images_without_labels[:10])
        suffix = " ..." if len(images_without_labels) > 10 else ""
        print(f"Sample images without labels: {preview}{suffix}")
    if labels_without_images:
        preview = ", ".join(str(p) for p in labels_without_images[:10])
        suffix = " ..." if len(labels_without_images) > 10 else ""
        print(f"Sample labels without images: {preview}{suffix}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect YOLO label files and optionally write class-remapped copies."
    )
    parser.add_argument("--images", type=Path, required=True, help="Directory containing images.")
    parser.add_argument("--labels", type=Path, required=True, help="Directory containing YOLO .txt labels.")
    parser.add_argument(
        "--remap",
        type=str,
        default=None,
        help='Optional class ID remapping such as "1:0,2:1". Writes copies to --out.',
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output folder for remapped label copies (defaults to <labels>_remapped when --remap is set).",
    )
    args = parser.parse_args()

    images_dir = args.images.resolve()
    labels_dir = args.labels.resolve()

    if not images_dir.is_dir():
        print(f"Error: images directory does not exist: {images_dir}", file=sys.stderr)
        return 1
    if not labels_dir.is_dir():
        print(f"Error: labels directory does not exist: {labels_dir}", file=sys.stderr)
        return 1

    report = inspect_labels(images_dir, labels_dir)
    print_report(report)

    if args.remap:
        try:
            remap = parse_remap(args.remap)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        out_dir = (args.out or labels_dir.with_name(f"{labels_dir.name}_remapped")).resolve()
        if out_dir == labels_dir:
            print("Error: --out must be a new folder different from --labels.", file=sys.stderr)
            return 1

        labels: dict[Path, Path] = report["labels"]  # type: ignore[assignment]
        written, remapped_count, unmapped = write_remapped_labels(labels, out_dir, remap)
        print("\n=== Remap Summary ===")
        print(f"Mapping applied:  {remap}")
        print(f"Output folder:    {out_dir}")
        print(f"Files written:    {written}")
        print(f"Boxes remapped:   {remapped_count}")
        if unmapped:
            print(f"Unmapped classes: {dict(sorted(unmapped.items()))}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

