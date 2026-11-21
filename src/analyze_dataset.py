from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageStat, UnidentifiedImageError

ImageFile.LOAD_TRUNCATED_IMAGES = False
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def blur_score(gray: Image.Image) -> float:
    # Variance of a simple Laplacian response; lower values often indicate blur.
    a = np.asarray(gray, dtype=np.float32)
    if min(a.shape) < 3:
        return 0.0
    lap = (
        -4.0 * a[1:-1, 1:-1]
        + a[:-2, 1:-1] + a[2:, 1:-1]
        + a[1:-1, :-2] + a[1:-1, 2:]
    )
    return float(lap.var())

def main():
    p = argparse.ArgumentParser(description="Analyze images without deleting low-quality files.")
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    p.add_argument("--output-dir", type=Path, default=Path("reports/dataset"))
    p.add_argument("--max-side-for-blur", type=int, default=512)
    args = p.parse_args()

    raw = args.raw_dir.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    rows, invalid = [], []
    counts = Counter()
    hashes = defaultdict(list)
    quality_buckets = Counter()

    for class_dir in sorted([d for d in raw.iterdir() if d.is_dir()]):
        label = class_dir.name.lower()
        if label not in {"real", "ai_generated"}:
            continue
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            counts[label] += 1
            try:
                with Image.open(path) as im:
                    im.verify()
                with Image.open(path) as im:
                    width, height = im.size
                    fmt = im.format or path.suffix.lower().lstrip(".")
                    rgb = im.convert("RGB")
                    gray = rgb.convert("L")
                    gray.thumbnail((args.max_side_for_blur, args.max_side_for_blur))
                    stat = ImageStat.Stat(gray)
                    brightness = float(stat.mean[0])
                    contrast = float(stat.stddev[0])
                    blur = blur_score(gray)
                size = path.stat().st_size
                digest = sha256_file(path)
                hashes[digest].append(str(path))
                # These are descriptive bins, not exclusion rules.
                if width < 256 or height < 256:
                    resolution_group = "small_below_256"
                elif width < 512 or height < 512:
                    resolution_group = "medium_256_to_511"
                else:
                    resolution_group = "large_512_plus"
                if blur < 30:
                    blur_group = "possibly_blurry_low_laplacian"
                elif blur < 100:
                    blur_group = "moderate_laplacian"
                else:
                    blur_group = "higher_laplacian"
                quality_buckets[(label, resolution_group, blur_group)] += 1
                rows.append({
                    "path": str(path.resolve()), "label": label,
                    "filename": path.name, "format": fmt,
                    "width": width, "height": height,
                    "file_size_bytes": size, "brightness_mean": round(brightness, 3),
                    "grayscale_contrast_std": round(contrast, 3),
                    "laplacian_variance": round(blur, 3),
                    "resolution_group": resolution_group,
                    "blur_indicator_group": blur_group,
                    "sha256": digest,
                })
            except (OSError, ValueError, UnidentifiedImageError) as e:
                invalid.append({"path": str(path), "error": str(e)})

    csv_path = out / "image_analysis.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    exact_duplicates = [
        {"sha256": digest, "paths": paths, "copies": len(paths)}
        for digest, paths in hashes.items() if len(paths) > 1
    ]
    report = {
        "raw_dir": str(raw),
        "counts_found": dict(counts),
        "valid_images_analyzed": len(rows),
        "invalid_or_unreadable_images": len(invalid),
        "exact_duplicate_groups": len(exact_duplicates),
        "exact_duplicate_extra_copies": sum(x["copies"] - 1 for x in exact_duplicates),
        "quality_distribution": [
            {"label": k[0], "resolution_group": k[1], "blur_indicator_group": k[2], "count": v}
            for k, v in sorted(quality_buckets.items())
        ],
        "invalid_files": invalid,
        "exact_duplicates": exact_duplicates,
        "note": "Low-quality readable images are retained. Quality groups are descriptive only.",
    }
    (out / "dataset_analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "valid_images": len(rows), "invalid_images": len(invalid),
        "exact_duplicate_groups": len(exact_duplicates),
        "csv": str(csv_path), "report": str(out / "dataset_analysis.json")
    }, indent=2))

if __name__ == "__main__":
    main()
