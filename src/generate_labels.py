from __future__ import annotations

import argparse
import csv
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
CLASS_NAMES = {
    "real": "real",
    "ai_generated": "ai_generated",
}

def main():
    parser = argparse.ArgumentParser(
        description="Create a CSV index from raw/real and raw/ai_generated."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/labels.csv"))
    args = parser.parse_args()

    raw_dir = args.raw_dir.expanduser().resolve()
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset folder not found: {raw_dir}")

    rows = []
    counts = {name: 0 for name in CLASS_NAMES.values()}
    missing = []

    # Case-insensitive directory matching, but the preferred names are real/ai_generated.
    child_dirs = {p.name.lower(): p for p in raw_dir.iterdir() if p.is_dir()}
    for folder_name, label in CLASS_NAMES.items():
        folder = child_dirs.get(folder_name)
        if folder is None:
            missing.append(folder_name)
            continue

        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({
                    "filename": path.name,
                    "label": label,
                    "path": str(path.resolve()),
                    "source_dataset": path.parent.name,
                    "source_folder": str(path.parent.resolve()),
                })
                counts[label] += 1

    if missing:
        raise FileNotFoundError(
            f"Missing class folder(s) under {raw_dir}: {', '.join(missing)}. "
            "Expected real/ and ai_generated/."
        )

    if not rows:
        raise RuntimeError(f"No supported image files found under {raw_dir}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["filename", "label", "path", "source_dataset", "source_folder"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV created: {args.output.resolve()}")
    print(f"REAL: {counts['real']:,}")
    print(f"AI_GENERATED: {counts['ai_generated']:,}")
    print(f"TOTAL: {len(rows):,}")

if __name__ == "__main__":
    main()
