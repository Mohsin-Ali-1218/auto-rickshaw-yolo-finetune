#!/usr/bin/env python3
"""Split paired YOLO images and labels into train/val/test folders deterministically."""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TRAILING_NUMBER_RE = re.compile(r"^(.*?)(\d+)$")


def parse_ratios(spec: str) -> tuple[float, float, float]:
    """Parse three comma-separated split ratios that sum to 1.0."""
    parts = [float(p.strip()) for p in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated ratios, got {spec!r}.")
    if any(p <= 0.0 for p in parts):
        raise ValueError(f"All split ratios must be positive, got {parts}.")
    total = sum(parts)
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}.")
    return parts[0], parts[1], parts[2]


def collect_pairs(images_dir: Path, labels_dir: Path) -> tuple[list[tuple[Path, Path]], int, int]:
    """Collect (image_path, label_path) pairs matched by relative stem."""
    images: dict[Path, Path] = {}
    for path in sorted(images_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            rel_stem = path.relative_to(images_dir).with_suffix("")
            images.setdefault(rel_stem, path)

    labels: dict[Path, Path] = {}
    for path in sorted(labels_dir.rglob("*.txt")):
        if path.is_file() and path.name.lower() != "classes.txt":
            rel_stem = path.relative_to(labels_dir).with_suffix("")
            labels.setdefault(rel_stem, path)

    paired_stems = sorted(set(images.keys()) & set(labels.keys()))
    pairs = [(images[stem], labels[stem]) for stem in paired_stems]
    unpaired_images = len(set(images.keys()) - set(labels.keys()))
    unpaired_labels = len(set(labels.keys()) - set(images.keys()))
    return pairs, unpaired_images, unpaired_labels


def detect_consecutive_sequences(image_paths: list[Path]) -> tuple[int, list[tuple[str, int]]]:
    """Count images that belong to consecutive-numbered filename runs."""
    groups: dict[str, list[int]] = defaultdict(list)
    for path in image_paths:
        match = TRAILING_NUMBER_RE.match(path.stem)
        if match:
            prefix, digits = match.group(1), match.group(2)
            groups[prefix].append(int(digits))

    sequential_image_count = 0
    notable_prefixes: list[tuple[str, int]] = []

    for prefix, numbers in groups.items():
        if len(numbers) < 3:
            continue
        sorted_nums = sorted(set(numbers))
        run_members = 0
        current_run = 1
        for prev, curr in zip(sorted_nums, sorted_nums[1:]):
            if 1 <= (curr - prev) <= 2:
                current_run += 1
            else:
                if current_run >= 3:
                    run_members += current_run
                current_run = 1
        if current_run >= 3:
            run_members += current_run

        if run_members >= 3:
            sequential_image_count += run_members
            notable_prefixes.append((prefix or "<numeric>", run_members))

    notable_prefixes.sort(key=lambda item: item[1], reverse=True)
    return sequential_image_count, notable_prefixes


def count_boxes_by_class(label_paths: list[Path]) -> dict[str, int]:
    """Count YOLO boxes per class ID across a list of label files."""
    counts: Counter[int] = Counter()
    for label_path in label_paths:
        for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                try:
                    counts[int(parts[0])] += 1
                except ValueError:
                    continue
    return {str(k): counts[k] for k in sorted(counts)}


def unique_dest_name(rel_path: Path) -> str:
    """Flatten nested relative paths safely while keeping plain filenames unchanged."""
    if len(rel_path.parts) == 1:
        return rel_path.name
    return "__".join(rel_path.parts)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Create a reproducible train/val/test split for a YOLO dataset."
    )
    parser.add_argument("--images", type=Path, required=True, help="Source images directory.")
    parser.add_argument("--labels", type=Path, required=True, help="Source labels directory.")
    parser.add_argument("--out", type=Path, required=True, help="Output root directory for the split.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--ratios",
        type=str,
        default="0.7,0.15,0.15",
        help="Comma-separated train,val,test ratios (default: 0.7,0.15,0.15).",
    )
    args = parser.parse_args()

    images_dir = args.images.resolve()
    labels_dir = args.labels.resolve()
    out_dir = args.out.resolve()

    if not images_dir.is_dir():
        print(f"Error: images directory not found: {images_dir}", file=sys.stderr)
        return 1
    if not labels_dir.is_dir():
        print(f"Error: labels directory not found: {labels_dir}", file=sys.stderr)
        return 1

    try:
        train_ratio, val_ratio, test_ratio = parse_ratios(args.ratios)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    pairs, unpaired_images, unpaired_labels = collect_pairs(images_dir, labels_dir)
    if not pairs:
        print("Error: no matching image/label pairs found.", file=sys.stderr)
        return 1

    if unpaired_images or unpaired_labels:
        print(
            f"[WARNING] Skipped unpaired files: {unpaired_images} images without labels, "
            f"{unpaired_labels} labels without images."
        )

    seq_count, seq_prefixes = detect_consecutive_sequences([img for img, _ in pairs])
    seq_fraction = seq_count / len(pairs)
    if seq_count >= 20 or seq_fraction >= 0.10:
        sample_prefixes = ", ".join(f"{pfx!r} ({cnt})" for pfx, cnt in seq_prefixes[:5])
        print(
            f"[WARNING] {seq_count}/{len(pairs)} ({seq_fraction:.1%}) filenames look like consecutive "
            "frames from the same sequence. Random splitting can place near-duplicate frames across "
            "train and test splits and inflate the test score."
        )
        if sample_prefixes:
            print(f"[WARNING] Top sequence prefixes: {sample_prefixes}")

    shuffled = list(pairs)
    rng = random.Random(args.seed)
    rng.shuffle(shuffled)

    total = len(shuffled)
    n_train = int(total * train_ratio)
    n_val = int(total * val_ratio)
    n_test = total - n_train - n_val

    splits = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }

    split_summary: dict[str, object] = {
        "seed": args.seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "total_pairs": total,
        "unpaired_images_skipped": unpaired_images,
        "unpaired_labels_skipped": unpaired_labels,
        "consecutive_sequence_images_detected": seq_count,
        "splits": {},
    }

    test_filenames: list[str] = []

    for split_name, split_pairs in splits.items():
        img_out_dir = out_dir / "images" / split_name
        lbl_out_dir = out_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        copied_labels: list[Path] = []
        for img_path, lbl_path in split_pairs:
            rel_img = img_path.relative_to(images_dir)
            flat_img_name = unique_dest_name(rel_img)
            flat_lbl_name = Path(flat_img_name).with_suffix(".txt").name

            shutil.copy2(img_path, img_out_dir / flat_img_name)
            dst_lbl = lbl_out_dir / flat_lbl_name
            shutil.copy2(lbl_path, dst_lbl)
            copied_labels.append(dst_lbl)

            if split_name == "test":
                test_filenames.append(flat_img_name)

        split_summary["splits"][split_name] = {  # type: ignore[index]
            "images": len(split_pairs),
            "boxes_per_class": count_boxes_by_class(copied_labels),
        }

    test_filenames.sort()
    (out_dir / "test_files.txt").write_text("\n".join(test_filenames) + ("\n" if test_filenames else ""), encoding="utf-8")
    (out_dir / "split_counts.json").write_text(json.dumps(split_summary, indent=2) + "\n", encoding="utf-8")

    print("=== Split Summary ===")
    print(f"Total pairs: {total} (seed={args.seed}, ratios={train_ratio}/{val_ratio}/{test_ratio})")
    print(f"Train: {n_train}, Val: {n_val}, Test: {n_test}")
    print(f"Wrote {out_dir / 'split_counts.json'} and {out_dir / 'test_files.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

