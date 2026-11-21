
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import repeat
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False

EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

LABELS = ("real", "ai_generated")


def inspect_image(path_text: str, verify: bool = False):
    """Inspect an image using a worker thread."""
    path = Path(path_text)

    try:
        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format or path.suffix.lower().lstrip(".")

            if width < 1 or height < 1:
                raise ValueError("Invalid image dimensions")

            if verify:
                image.verify()

        return (
            path_text, True, "", width, height, image_format
        )

    except Exception as exc:
        return (
            path_text,
            False,
            f"{type(exc).__name__}: {exc}",
            "",
            "",
            ""
        )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def discover_images(folder: Path):
    """Fast recursive directory scan using os.walk."""
    discovered = []

    for root, _, filenames in os.walk(folder):
        for filename in filenames:
            path = Path(root) / filename

            if path.suffix.lower() in EXTENSIONS:
                discovered.append(str(path.resolve()))

    discovered.sort(key=str.casefold)
    return discovered


def main():
    parser = argparse.ArgumentParser(
        description="Fast image inventory and dataset manifest preparation."
    )

    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/manifest_dataset")
    )
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)

    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Fully decode/verify every image. Slower."
    )

    parser.add_argument(
        "--deduplicate-exact",
        action="store_true",
        help="Calculate SHA256 and keep exact duplicates in the same split."
    )

    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete only the output directory before preparation."
    )

    parser.add_argument(
        "--labels-output",
        type=Path,
        default=None,
        help="Optional labels CSV path. Default: data/labels.csv."
    )

    args = parser.parse_args()

    if (
        min(args.train, args.val, args.test) <= 0
        or abs(args.train + args.val + args.test - 1) > 1e-6
    ):
        parser.error("Train, validation and test ratios must sum to 1.")

    if args.workers < 1:
        parser.error("--workers must be at least 1.")

    started = time.time()

    raw = args.raw_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()

    labels_path = (
        args.labels_output.expanduser().resolve()
        if args.labels_output
        else output.parent / "labels.csv"
    )

    if not raw.is_dir():
        raise FileNotFoundError(f"Raw dataset folder not found: {raw}")

    class_dirs = {
        folder.name.lower(): folder
        for folder in raw.iterdir()
        if folder.is_dir()
    }

    missing = [label for label in LABELS if label not in class_dirs]

    if missing:
        raise FileNotFoundError(
            f"Missing class folders under {raw}: {missing}"
        )

    if args.clean and output.exists():
        shutil.rmtree(output)

    output.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Discover files.
    paths_by_label = {}

    print("\nScanning dataset folders...")

    for label in LABELS:
        paths = discover_images(class_dirs[label])
        paths_by_label[label] = paths

        print(f"{label}: {len(paths):,} discovered")

    total_discovered = sum(len(v) for v in paths_by_label.values())

    if total_discovered == 0:
        raise RuntimeError("No supported image files found.")

    
    # 2. Inspect files and write labels.csv progressively.
    valid_by_label = {label: [] for label in LABELS}
    invalid_rows = []
    inspected_count = 0

    print(
        f"\nInspecting {total_discovered:,} images "
        f"with {args.workers} worker threads..."
    )

    with labels_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as labels_file:

        label_writer = csv.DictWriter(
            labels_file,
            fieldnames=[
                "path",
                "label",
                "source_dataset",
                "status",
                "error",
                "width",
                "height",
                "format"
            ]
        )

        label_writer.writeheader()

        with ThreadPoolExecutor(max_workers=args.workers) as executor:

            for label in LABELS:
                paths = paths_by_label[label]

                # Process every batch.
                for batch_start in range(0, len(paths), 1000):

                    batch = paths[batch_start:batch_start + 1000]

                    results = executor.map(
                        inspect_image,
                        batch,
                        repeat(args.verify_images)
                    )

                    # IMPORTANT: Process each batch before moving
                    # to the next batch.
                    for result in results:

                        (
                            path_text,
                            valid,
                            error,
                            width,
                            height,
                            image_format
                        ) = result

                        inspected_count += 1

                        if valid:
                            valid_by_label[label].append(path_text)
                            status = "valid"
                        else:
                            status = "invalid"

                            invalid_rows.append({
                                "path": path_text,
                                "error": error
                            })

                        label_writer.writerow({
                            "path": path_text,
                            "label": label,
                            "source_dataset": Path(path_text).parent.name,
                            "status": status,
                            "error": error,
                            "width": width,
                            "height": height,
                            "format": image_format
                        })

                    if inspected_count % 5000 < len(batch):
                        print(
                            f"Inspected {inspected_count:,}/"
                            f"{total_discovered:,}"
                        )


    valid_total = sum(len(v) for v in valid_by_label.values())

    print("\nInspection completed.")
    print(f"Valid images: {valid_total:,}")
    print(f"Invalid images: {len(invalid_rows):,}")
    print(f"Labels CSV: {labels_path}")

    # 3. Optional exact duplicate hashing.
    hashes = {}

    if args.deduplicate_exact:
        print("\nCalculating SHA256 hashes. This may take time...")

        for label in LABELS:
            for path_text in valid_by_label[label]:
                hashes[path_text] = sha256_file(Path(path_text))

            print(f"Hashed {label}: {len(valid_by_label[label]):,}")

    # 4. Create class-wise splits.
    rng = random.Random(args.seed)
    assignments = {}
    duplicate_hash_split_check = defaultdict(set)

    counts = {
        split: {label: 0 for label in LABELS}
        for split in ("train", "val", "test")
    }

    for label in LABELS:
        label_paths = valid_by_label[label]

        if args.deduplicate_exact:
            groups = defaultdict(list)

            for path_text in label_paths:
                groups[hashes[path_text]].append(path_text)

            units = list(groups.values())
        else:
            units = [[path_text] for path_text in label_paths]

        rng.shuffle(units)

        n = len(units)

        if n < 3:
            raise RuntimeError(
                f"Class {label} has fewer than 3 valid split units."
            )

        n_train = int(n * args.train)
        n_val = int(n * args.val)

        n_train = max(1, min(n_train, n - 2))
        n_val = max(1, min(n_val, n - n_train - 1))

        split_units = (
            [("train", unit) for unit in units[:n_train]]
            + [
                ("val", unit)
                for unit in units[n_train:n_train + n_val]
            ]
            + [
                ("test", unit)
                for unit in units[n_train + n_val:]
            ]
        )

        for split, unit in split_units:
            for path_text in unit:
                assignments[path_text] = (split, label)
                counts[split][label] += 1

                if args.deduplicate_exact:
                    duplicate_hash_split_check[
                        hashes[path_text]
                    ].add(split)

    if args.deduplicate_exact:
        leakage = [
            key
            for key, splits in duplicate_hash_split_check.items()
            if len(splits) > 1
        ]

        if leakage:
            raise RuntimeError(
                f"Exact duplicate leakage found: {len(leakage)} groups."
            )

    # 5. Write manifest.
    manifest_path = output / "manifest.csv"

    with manifest_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as manifest_file:

        writer = csv.DictWriter(
            manifest_file,
            fieldnames=[
                "split",
                "label",
                "path",
                "sha256",
                "source_dataset"
            ]
        )

        writer.writeheader()

        for label in LABELS:
            for path_text in valid_by_label[label]:
                split, assigned_label = assignments[path_text]

                writer.writerow({
                    "split": split,
                    "label": assigned_label,
                    "path": path_text,
                    "sha256": hashes.get(path_text, ""),
                    "source_dataset": Path(path_text).parent.name
                })

    # 6. Write invalid image report.
    invalid_path = output / "invalid_images.csv"

    with invalid_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as invalid_file:

        writer = csv.DictWriter(
            invalid_file,
            fieldnames=["path", "error"]
        )

        writer.writeheader()
        writer.writerows(invalid_rows)

    # 7. Save report.
    report = {
        "raw_dir": str(raw),
        "output_dir": str(output),
        "labels_csv": str(labels_path),
        "manifest": str(manifest_path),
        "seed": args.seed,
        "ratios": {
            "train": args.train,
            "val": args.val,
            "test": args.test
        },
        "counts": counts,
        "total_discovered": total_discovered,
        "total_manifest_rows": len(assignments),
        "invalid_images": len(invalid_rows),
        "verify_images": args.verify_images,
        "exact_deduplication_enabled": args.deduplicate_exact,
        "exact_duplicate_leakage_groups": (
            0 if args.deduplicate_exact else None
        ),
        "image_policy": (
            "Readable low-quality images are retained. "
            "No quality-based filtering."
        ),
        "storage_policy": (
            "Original images are referenced by absolute paths. "
            "No image copies are made."
        ),
        "elapsed_seconds": round(time.time() - started, 2)
    }

    report_path = output / "dataset_report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("\n========== PREPARATION COMPLETE ==========")
    print(json.dumps(report, indent=2))
    print("\nGenerated files:")
    print(f"Labels:   {labels_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Invalid:  {invalid_path}")
    print(f"Report:   {report_path}")
    print("\nNo image files were copied or moved.")


if __name__ == "__main__":
    main()
