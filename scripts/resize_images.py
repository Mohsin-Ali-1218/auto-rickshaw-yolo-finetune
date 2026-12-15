#!/usr/bin/env python3
"""Resize YOLO dataset images so their longest side is at most --max-side, copying labels unchanged."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
RESAMPLE_FILTER = getattr(Image, "Resampling", Image).LANCZOS


def resize_image_if_needed(src: Path, dst: Path, max_side: int) -> bool:
    """Copy or resize an image keeping aspect ratio; returns True if resized."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        width, height = img.size
        longest = max(width, height)
        if longest <= max_side:
            shutil.copy2(src, dst)
            return False

        scale = max_side / float(longest)
        new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
        resized = img.resize(new_size, RESAMPLE_FILTER)

        ext = dst.suffix.lower()
        if ext in {".jpg", ".jpeg"}:
            if resized.mode not in {"RGB", "L"}:
                resized = resized.convert("RGB")
            resized.save(dst, quality=95, optimize=True)
        else:
            resized.save(dst)
        return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resize images to at most --max-side pixels on the longest edge and copy YOLO labels unchanged."
    )
    parser.add_argument("--images", type=Path, required=True, help="Input images folder.")
    parser.add_argument("--labels", type=Path, required=True, help="Input YOLO labels folder.")
    parser.add_argument("--out", type=Path, required=True, help="Output folder (writes out/images and out/labels).")
    parser.add_argument("--max-side", type=int, default=1280, help="Maximum longest side in pixels (default: 1280).")
    args = parser.parse_args()

    if args.max_side <= 0:
        print("Error: --max-side must be positive.", file=sys.stderr)
        return 1

    images_dir = args.images.resolve()
    labels_dir = args.labels.resolve()
    out_dir = args.out.resolve()

    if not images_dir.is_dir():
        print(f"Error: images directory does not exist: {images_dir}", file=sys.stderr)
        return 1
    if not labels_dir.is_dir():
        print(f"Error: labels directory does not exist: {labels_dir}", file=sys.stderr)
        return 1

    out_images_dir = out_dir / "images"
    out_labels_dir = out_dir / "labels"
    if out_images_dir == images_dir or out_labels_dir == labels_dir:
        print("Error: output folder must be distinct from input folders.", file=sys.stderr)
        return 1

    total_images = 0
    resized_count = 0
    copied_count = 0

    for src_img in sorted(images_dir.rglob("*")):
        if not src_img.is_file() or src_img.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        rel = src_img.relative_to(images_dir)
        dst_img = out_images_dir / rel
        was_resized = resize_image_if_needed(src_img, dst_img, args.max_side)
        total_images += 1
        if was_resized:
            resized_count += 1
        else:
            copied_count += 1

    labels_copied = 0
    for src_lbl in sorted(labels_dir.rglob("*.txt")):
        if not src_lbl.is_file():
            continue
        rel = src_lbl.relative_to(labels_dir)
        dst_lbl = out_labels_dir / rel
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_lbl, dst_lbl)
        labels_copied += 1

    print("=== Resize Summary ===")
    print(f"Max longest side: {args.max_side} px")
    print(f"Images processed: {total_images} (resized: {resized_count}, copied unchanged: {copied_count})")
    print(f"Labels copied:    {labels_copied}")
    print(f"Output directory: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

