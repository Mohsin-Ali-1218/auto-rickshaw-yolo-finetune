#!/usr/bin/env python3
"""Convert polygon-format YOLO label lines to enclosing axis-aligned bounding boxes."""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path


def clip01(value: float) -> float:
    """Clamp a floating-point value to [0.0, 1.0]."""
    return max(0.0, min(1.0, value))


def convert_line(raw_line: str) -> tuple[str, str | None]:
    """Process one non-empty YOLO label line.

    Returns (status, output_line) where status is one of:
    - 'unchanged': already a 5-value box line
    - 'converted': polygon line converted to 'class cx cy w h'
    - 'dropped': line could not be converted
    """
    stripped = raw_line.strip()
    parts = stripped.split()

    if len(parts) == 5:
        return "unchanged", raw_line.rstrip("\r\n")

    coord_count = len(parts) - 1
    if coord_count < 6 or coord_count % 2 != 0:
        return "dropped", None

    try:
        class_id = int(parts[0])
        coords = [float(token) for token in parts[1:]]
    except ValueError:
        return "dropped", None

    if any(not math.isfinite(val) for val in coords):
        return "dropped", None

    xs = [clip01(x) for x in coords[0::2]]
    ys = [clip01(y) for y in coords[1::2]]

    x_min = min(xs)
    x_max = max(xs)
    y_min = min(ys)
    y_max = max(ys)

    cx = (x_min + x_max) / 2.0
    cy = (y_min + y_max) / 2.0
    w = x_max - x_min
    h = y_max - y_min

    return "converted", f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def process_labels(labels_dir: Path, out_dir: Path) -> tuple[int, int, int, int]:
    """Convert polygon lines across all .txt label files into out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)

    total_files = 0
    files_changed = 0
    lines_converted = 0
    lines_dropped = 0

    for src_path in sorted(labels_dir.rglob("*.txt")):
        if not src_path.is_file():
            continue

        rel_path = src_path.relative_to(labels_dir)
        dst_path = out_dir / rel_path
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        if src_path.name.lower() == "classes.txt":
            shutil.copy2(src_path, dst_path)
            continue

        total_files += 1
        text = src_path.read_text(encoding="utf-8", errors="replace")
        raw_lines = [line for line in text.splitlines() if line.strip()]

        if not raw_lines:
            dst_path.write_text("", encoding="utf-8")
            continue

        output_lines: list[str] = []
        file_modified = False

        for raw_line in raw_lines:
            status, result_line = convert_line(raw_line)
            if status == "unchanged" and result_line is not None:
                output_lines.append(result_line)
            elif status == "converted" and result_line is not None:
                output_lines.append(result_line)
                lines_converted += 1
                file_modified = True
            else:
                lines_dropped += 1
                file_modified = True

        if file_modified:
            files_changed += 1

        output_text = ("\n".join(output_lines) + "\n") if output_lines else ""
        dst_path.write_text(output_text, encoding="utf-8")

    return total_files, files_changed, lines_converted, lines_dropped


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert polygon YOLO labels into enclosing axis-aligned bounding boxes."
    )
    parser.add_argument("--labels", type=Path, required=True, help="Input directory containing YOLO .txt labels.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory (must differ from --labels).")
    args = parser.parse_args()

    labels_dir = args.labels.resolve()
    out_dir = args.out.resolve()

    if not labels_dir.is_dir():
        print(f"Error: labels directory does not exist: {labels_dir}", file=sys.stderr)
        return 1

    if out_dir == labels_dir:
        print("Error: --out must be a new folder different from --labels.", file=sys.stderr)
        return 1

    total_files, files_changed, lines_converted, lines_dropped = process_labels(labels_dir, out_dir)

    print("=== Polygon Label Conversion Summary ===")
    print(f"Label files processed: {total_files}")
    print(f"Files changed:         {files_changed}")
    print(f"Lines converted:       {lines_converted}")
    print(f"Lines dropped:         {lines_dropped}")
    print(f"Output directory:      {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

