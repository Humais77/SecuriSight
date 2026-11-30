
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    get_cosine_schedule_with_warmup,
)

ImageFile.LOAD_TRUNCATED_IMAGES = False

# ---------------------------------------------------------------------
# SECURISIGHT - SEQUENTIAL ViT TRAINING
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

ID2LABEL = {
    0: "REAL",
    1: "AI_GENERATED",
}

LABEL2ID = {
    "REAL": 0,
    "AI_GENERATED": 1,
}

SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "test": "test",
}


# ---------------------------------------------------------------------
# PATH AND LABEL HELPERS
# ---------------------------------------------------------------------

def resolve_path(value: str | Path) -> Path:
    """Resolve absolute or project-relative paths."""
    path = Path(value).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (ROOT / path).resolve()


def parse_label(value: Any) -> int:
    """Convert manifest labels into REAL=0 and AI_GENERATED=1."""
    label = str(value).strip().lower()

    real_labels = {
        "0",
        "real",
        "original",
        "authentic",
        "human",
    }

    ai_labels = {
        "1",
        "ai",
        "ai_generated",
        "ai-generated",
        "generated",
        "fake",
        "synthetic",
    }

    if label in real_labels:
        return 0

    if label in ai_labels:
        return 1

    raise ValueError(
        f"Unknown label in manifest: {value!r}. "
        "Expected REAL/0 or AI_GENERATED/1."
    )


# ---------------------------------------------------------------------
# MANIFEST LOADING
# ---------------------------------------------------------------------

def load_manifest(
    manifest_path: Path,
) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[tuple[str, int]]]:

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    train_samples = []
    val_samples = []
    test_samples = []

    required_columns = {"split", "label", "path"}

    with manifest_path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        columns = set(reader.fieldnames or [])

        missing_columns = required_columns - columns

        if missing_columns:
            raise ValueError(
                f"Manifest is missing columns: {sorted(missing_columns)}. "
                f"Found columns: {sorted(columns)}"
            )

        missing_files = []

        for row_number, row in enumerate(reader, start=2):

            split_value = str(row["split"]).strip().lower()

            if split_value not in SPLIT_ALIASES:
                raise ValueError(
                    f"Unknown split {split_value!r} "
                    f"at manifest row {row_number}."
                )

            split = SPLIT_ALIASES[split_value]
            label = parse_label(row["label"])

            image_value = str(row["path"]).strip()

            if not image_value:
                raise ValueError(
                    f"Empty image path at manifest row {row_number}."
                )

            image_path = resolve_path(image_value)

            if not image_path.is_file():
                missing_files.append(
                    (row_number, str(image_path))
                )
                continue

            sample = (str(image_path), label)

            if split == "train":
                train_samples.append(sample)

            elif split == "val":
                val_samples.append(sample)

            elif split == "test":
                test_samples.append(sample)

    if missing_files:
        examples = "\n".join(
            f"  Row {row}: {path}"
            for row, path in missing_files[:10]
        )

        raise FileNotFoundError(
            f"Found {len(missing_files)} missing image files.\n"
            f"First missing paths:\n{examples}"
        )

    if not train_samples:
        raise RuntimeError("No training images found in the manifest.")

    if not val_samples:
        raise RuntimeError("No validation images found in the manifest.")

    if not test_samples:
        raise RuntimeError("No test images found in the manifest.")

    print("\nManifest summary:")
    print(f"Training images:   {len(train_samples):,}")
    print(f"Validation images: {len(val_samples):,}")
    print(f"Test images:       {len(test_samples):,}")

    return train_samples, val_samples, test_samples


# ---------------------------------------------------------------------
# STRATIFIED TRAINING ORDER
# ---------------------------------------------------------------------

def stratify_training_samples(
    samples: list[tuple[str, int]],
    seed: int = 42,
) -> list[tuple[str, int]]:
    """
    Shuffle each class independently and interleave them proportionally.

    This prevents a class-grouped manifest from producing a batch
    containing only REAL or only AI_GENERATED images.

    The ordering is deterministic for the same dataset and seed.
    """

    class_samples = {
        0: [sample for sample in samples if sample[1] == 0],
        1: [sample for sample in samples if sample[1] == 1],
    }

    real_count = len(class_samples[0])
    ai_count = len(class_samples[1])

    if real_count == 0 or ai_count == 0:
        raise RuntimeError(
            "Both classes are required for training. "
            f"REAL={real_count:,}, AI_GENERATED={ai_count:,}"
        )

    rng = random.Random(seed)

    for group in class_samples.values():
        rng.shuffle(group)

    combined = []

    for label, group in class_samples.items():

        count = len(group)

        for index, sample in enumerate(group):

            position = (index + 0.5) / count

            combined.append(
                (position, label, sample)
            )

    combined.sort(
        key=lambda item: (item[0], item[1])
    )

    ordered_samples = [
        item[2] for item in combined
    ]

    print("\nStratified training dataset:")
    print(f"REAL:         {real_count:,}")
    print(f"AI_GENERATED: {ai_count:,}")
    print(f"TOTAL:        {len(ordered_samples):,}")

    return ordered_samples


def print_batch_distribution(
    samples: list[tuple[str, int]],
    batch_number: int,
) -> None:

    real_count = sum(
        1 for _, label in samples if label == 0
    )

    ai_count = sum(
        1 for _, label in samples if label == 1
    )

    print(f"\nBatch {batch_number:03d} class distribution:")
    print(f"REAL:         {real_count:,}")
    print(f"AI_GENERATED: {ai_count:,}")
    print(f"TOTAL:        {len(samples):,}")

    if real_count == 0 or ai_count == 0:
        raise RuntimeError(
            f"Batch {batch_number} does not contain both classes. "
            f"REAL={real_count}, AI_GENERATED={ai_count}"
        )


# ---------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------

class ManifestDataset(Dataset):

    def __init__(
        self,
        samples: list[tuple[str, int]],
        processor,
    ):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")

                processed = self.processor(
                    images=image,
                    return_tensors="pt",
                )

                pixel_values = processed["pixel_values"].squeeze(0)

            return {
                "pixel_values": pixel_values,
                "labels": torch.tensor(
                    label,
                    dtype=torch.long,
                ),
            }

        except Exception as error:
            raise RuntimeError(
                f"Failed to load image: {image_path}\n"
                f"Reason: {error}"
            ) from error


# ---------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------

def calculate_metrics(
    predictions: list[int],
    targets: list[int],
) -> dict:

    predictions_array = np.asarray(predictions)
    targets_array = np.asarray(targets)

    true_positive = int(
        np.sum(
            (predictions_array == 1) &
            (targets_array == 1)
        )
    )

    true_negative = int(
        np.sum(
            (predictions_array == 0) &
            (targets_array == 0)
        )
    )

    false_positive = int(
        np.sum(
            (predictions_array == 1) &
            (targets_array == 0)
        )
    )

    false_negative = int(
        np.sum(
            (predictions_array == 0) &
            (targets_array == 1)
        )
    )

    total = len(targets_array)

    accuracy = (
        (true_positive + true_negative) / total
        if total else 0.0
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) else 0.0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": [
            [true_negative, false_positive],
            [false_negative, true_positive],
        ],
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_positive": true_positive,
        "total": total,
    }


# ---------------------------------------------------------------------
# EVALUATION
# ---------------------------------------------------------------------

def evaluate(
    model,
    loader,
    device: torch.device,
    use_amp: bool,
) -> dict:

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_predictions = []
    all_targets = []

    with torch.no_grad():

        for batch in loader:

            pixel_values = batch["pixel_values"].to(
                device,
                non_blocking=True,
            )

            labels = batch["labels"].to(
                device,
                non_blocking=True,
            )

            with torch.cuda.amp.autocast(
                enabled=use_amp
            ):

                outputs = model(
                    pixel_values=pixel_values,
                    labels=labels,
                )

                loss = outputs.loss

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            predictions = outputs.logits.argmax(dim=-1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_targets.extend(
                labels.cpu().tolist()
            )

    metrics = calculate_metrics(
        all_predictions,
        all_targets,
    )

    metrics["loss"] = (
        total_loss / total_samples
        if total_samples else 0.0
    )

    return metrics


# ---------------------------------------------------------------------
# JSON AND CHECKPOINT HELPERS
# ---------------------------------------------------------------------

def save_json(path: Path, data: dict) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            default=str,
        )

    temporary_path.replace(path)


def load_checkpoint(path: Path, device: torch.device) -> dict:

    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )

    except TypeError:
        # Compatibility with older PyTorch versions.
        return torch.load(
            path,
            map_location=device,
        )


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    best_val_loss: float,
    best_epoch: int,
    no_improve: int,
    history: list,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "no_improve": no_improve,
        "history": history,
    }

    temporary_path = path.with_suffix(".tmp")

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(path)


def get_manifest_fingerprint(manifest_path: Path) -> str:

    digest = hashlib.sha256()

    with manifest_path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ---------------------------------------------------------------------
# MODEL LOADING
# ---------------------------------------------------------------------

def load_model(
    start_model: Path,
    device: torch.device,
):
    print(f"\nLoading model: {start_model}")

    if not start_model.exists():
        raise FileNotFoundError(
            f"Starting model not found: {start_model}"
        )

    processor = AutoImageProcessor.from_pretrained(
        str(start_model)
    )

    model = AutoModelForImageClassification.from_pretrained(
        str(start_model),
        num_labels=2,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    model.to(device)

    return model, processor


# ---------------------------------------------------------------------
# TRAINING ONE EPOCH
# ---------------------------------------------------------------------

def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    scaler,
    device: torch.device,
    gradient_accumulation: int,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
) -> float:

    model.train()

    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_samples = 0

    total_batches = len(loader)

    for step, batch in enumerate(loader):

        pixel_values = batch["pixel_values"].to(
            device,
            non_blocking=True,
        )

        labels = batch["labels"].to(
            device,
            non_blocking=True,
        )

        with torch.cuda.amp.autocast(
            enabled=use_amp
        ):

            outputs = model(
                pixel_values=pixel_values,
                labels=labels,
            )

            loss = outputs.loss

            scaled_loss = loss / gradient_accumulation

        scaler.scale(scaled_loss).backward()

        should_update = (
            (step + 1) % gradient_accumulation == 0
            or (step + 1) == total_batches
        )

        if should_update:

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            scaler.step(optimizer)
            scaler.update()

            scheduler.step()

            optimizer.zero_grad(set_to_none=True)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        if (step + 1) % 100 == 0 or (step + 1) == total_batches:

            print(
                f"\rEpoch {epoch}/{total_epochs} "
                f"| Batch {step + 1}/{total_batches} "
                f"| Loss: {loss.item():.4f}",
                end="",
                flush=True,
            )

    print()

    return (
        total_loss / total_samples
        if total_samples else 0.0
    )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="SecuriSight sequential ViT training"
    )

    parser.add_argument(
        "--start-model",
        type=str,
        default="outputs/vit-real-vs-ai-v2",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/vit-real-vs-ai-batched",
    )

    parser.add_argument(
        "--manifest",
        type=str,
        default="data/processed/manifest.csv",
    )

    parser.add_argument(
        "--batch-images",
        type=int,
        default=10000,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-5,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
    )

    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
    )

    args = parser.parse_args()

    if args.batch_images <= 0:
        raise ValueError("--batch-images must be greater than zero.")

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than zero.")

    if args.gradient_accumulation <= 0:
        raise ValueError(
            "--gradient-accumulation must be greater than zero."
        )

    if args.epochs <= 0:
        raise ValueError("--epochs must be greater than zero.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is not available. "
            "Enable a GPU runtime in Google Colab."
        )

    device = torch.device(args.device)

    use_amp = device.type == "cuda"

    manifest_path = resolve_path(args.manifest)
    start_model_path = resolve_path(args.start_model)
    output_dir = resolve_path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    progress_path = output_dir / "training_progress.json"

    print("\n" + "=" * 65)
    print("SECURISIGHT - SEQUENTIAL ViT TRAINING")
    print("=" * 65)

    print(f"Device: {device}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(0)}"
        )

    print(f"Manifest: {manifest_path}")
    print(f"Starting model: {start_model_path}")
    print(f"Output directory: {output_dir}")

    # -------------------------------------------------------------
    # Load manifest and stratify training data.
    # -------------------------------------------------------------

    train_samples, val_samples, test_samples = load_manifest(
        manifest_path
    )

    train_samples = stratify_training_samples(
        train_samples,
        seed=args.seed,
    )

    total_images = len(train_samples)

    total_stages = math.ceil(
        total_images / args.batch_images
    )

    print("\nTraining plan:")
    print(f"Total training images: {total_images:,}")
    print(f"Images per stage:      {args.batch_images:,}")
    print(f"Total training stages: {total_stages}")

    # -------------------------------------------------------------
    # Validate existing progress.
    # -------------------------------------------------------------

    manifest_fingerprint = get_manifest_fingerprint(
        manifest_path
    )

    if progress_path.exists():

        with progress_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            progress = json.load(file)

        if progress.get("manifest_fingerprint") != manifest_fingerprint:
            raise RuntimeError(
                "The manifest has changed since the previous run. "
                "Do not reuse this output directory with a different "
                "manifest. Use a new --output-dir or restore the "
                "original manifest."
            )

        if progress.get("batch_images") != args.batch_images:
            raise RuntimeError(
                "The batch size has changed since the previous run. "
                "Keep --batch-images unchanged while continuing "
                "this training sequence."
            )

        if progress.get("seed") != args.seed:
            raise RuntimeError(
                "The seed has changed since the previous run. "
                "Keep --seed unchanged while continuing training."
            )

    else:

        progress = {
            "manifest_fingerprint": manifest_fingerprint,
            "batch_images": args.batch_images,
            "seed": args.seed,
            "total_training_images": total_images,
            "total_stages": total_stages,
            "completed_batches": 0,
            "status": "in_progress",
        }

        save_json(
            progress_path,
            progress,
        )

    completed_batches = int(
        progress.get("completed_batches", 0)
    )

    if completed_batches >= total_stages:

        print("\nAll training batches are already completed.")

        final_metrics_path = output_dir / "final_metrics.json"

        if final_metrics_path.exists():
            print(f"Final metrics: {final_metrics_path}")
        else:
            print(
                "No final metrics file found. "
                "The final evaluation may not have completed."
            )

        return

    # -------------------------------------------------------------
    # Select exactly one stage for this execution.
    # -------------------------------------------------------------

    stage_number = completed_batches + 1

    start_index = (
        stage_number - 1
    ) * args.batch_images

    end_index = min(
        start_index + args.batch_images,
        total_images,
    )

    stage_samples = train_samples[
        start_index:end_index
    ]

    print("\n" + "=" * 65)
    print(
        f"STARTING STAGE {stage_number}/{total_stages}"
    )
    print("=" * 65)

    print(
        f"Unique training images: "
        f"{start_index + 1:,} - {end_index:,}"
    )

    print_batch_distribution(
        stage_samples,
        stage_number,
    )

    # -------------------------------------------------------------
    # Stage directories.
    # -------------------------------------------------------------

    stage_dir = output_dir / f"batch_{stage_number:03d}"

    best_model_dir = stage_dir / "best_model"

    checkpoint_path = stage_dir / "last_checkpoint.pt"

    stage_metrics_path = stage_dir / "stage_metrics.json"

    stage_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -------------------------------------------------------------
    # Create datasets and loaders.
    # -------------------------------------------------------------

    model, processor = load_model(
        start_model_path,
        device,
    )

    if stage_number > 1 and not checkpoint_path.exists():

        previous_checkpoint = (
            output_dir
            / f"batch_{stage_number - 1:03d}"
            / "last_checkpoint.pt"
        )

        if not previous_checkpoint.exists():
            raise FileNotFoundError(
                "Previous stage checkpoint not found: "
                f"{previous_checkpoint}"
            )

        print(
            f"\nLoading weights from previous stage: "
            f"{previous_checkpoint}"
        )

        previous_state = load_checkpoint(
            previous_checkpoint,
            device,
        )

        model.load_state_dict(
            previous_state["model_state"]
        )

    train_dataset = ManifestDataset(
        stage_samples,
        processor,
    )

    val_dataset = ManifestDataset(
        val_samples,
        processor,
    )

    train_generator = torch.Generator()
    train_generator.manual_seed(
        args.seed + stage_number
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=use_amp,
        persistent_workers=args.workers > 0,
        generator=train_generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_amp,
        persistent_workers=args.workers > 0,
    )

    # -------------------------------------------------------------
    # Optimizer and global scheduler.
    # -------------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Calculate expected optimizer updates across all stages.
    total_optimizer_steps = 0

    for stage_index in range(total_stages):

        stage_start = (
            stage_index * args.batch_images
        )

        stage_end = min(
            stage_start + args.batch_images,
            total_images,
        )

        stage_size = stage_end - stage_start

        stage_batches = math.ceil(
            stage_size / args.batch_size
        )

        stage_updates = math.ceil(
            stage_batches / args.gradient_accumulation
        )

        total_optimizer_steps += (
            stage_updates * args.epochs
        )

    warmup_steps = int(
        total_optimizer_steps * args.warmup_ratio
    )

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=use_amp
    )

    # -------------------------------------------------------------
    # Resume interrupted stage or continue from previous stage.
    # -------------------------------------------------------------

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    history = []

    if checkpoint_path.exists():

        print("\nResuming interrupted stage...")

        checkpoint = load_checkpoint(
            checkpoint_path,
            device,
        )

        model.load_state_dict(
            checkpoint["model_state"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state"]
        )

        start_epoch = int(
            checkpoint["epoch"]
        ) + 1

        best_val_loss = float(
            checkpoint["best_val_loss"]
        )

        best_epoch = int(
            checkpoint["best_epoch"]
        )

        no_improve = int(
            checkpoint["no_improve"]
        )

        history = checkpoint.get(
            "history",
            [],
        )

        print(
            f"Resuming from epoch {start_epoch}/{args.epochs}"
        )

    elif stage_number > 1:

        previous_checkpoint = (
            output_dir
            / f"batch_{stage_number - 1:03d}"
            / "last_checkpoint.pt"
        )

        checkpoint = load_checkpoint(
            previous_checkpoint,
            device,
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state"]
        )

        print(
            "Previous model weights and optimizer state loaded."
        )

    # -------------------------------------------------------------
    # Training loop.
    # -------------------------------------------------------------

    if start_epoch > args.epochs:

        print(
            "\nThis stage already reached its final epoch. "
            "Completing stage bookkeeping."
        )

    for epoch in range(
        start_epoch,
        args.epochs + 1,
    ):

        print("\n" + "-" * 65)
        print(
            f"Stage {stage_number}/{total_stages} "
            f"| Epoch {epoch}/{args.epochs}"
        )
        print("-" * 65)

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            gradient_accumulation=args.gradient_accumulation,
            use_amp=use_amp,
            epoch=epoch,
            total_epochs=args.epochs,
        )

        val_metrics = evaluate(
            model,
            val_loader,
            device,
            use_amp,
        )

        val_loss = val_metrics["loss"]

        print(f"\nTraining loss:   {train_loss:.6f}")
        print(f"Validation loss: {val_loss:.6f}")
        print(
            f"Validation accuracy: "
            f"{val_metrics['accuracy'] * 100:.2f}%"
        )
        print(
            f"Validation precision: "
            f"{val_metrics['precision'] * 100:.2f}%"
        )
        print(
            f"Validation recall: "
            f"{val_metrics['recall'] * 100:.2f}%"
        )
        print(
            f"Validation F1: "
            f"{val_metrics['f1'] * 100:.2f}%"
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation": val_metrics,
        })

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0

            print("\nNew best validation model. Saving...")

            if best_model_dir.exists():
                shutil.rmtree(best_model_dir)

            model.save_pretrained(
                best_model_dir
            )

            processor.save_pretrained(
                best_model_dir
            )

        else:

            no_improve += 1

            print(
                f"\nNo validation improvement: "
                f"{no_improve}/{args.patience}"
            )

        # Save a complete resumable checkpoint after every epoch.
        save_checkpoint(
            path=checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch,
            best_val_loss=best_val_loss,
            best_epoch=best_epoch,
            no_improve=no_improve,
            history=history,
        )

        print(
            f"Checkpoint saved: {checkpoint_path}"
        )

        if no_improve >= args.patience:

            print(
                "\nEarly stopping triggered for this stage."
            )

            break

    # -------------------------------------------------------------
    # Save stage results.
    # -------------------------------------------------------------

    stage_metrics = {
        "stage": stage_number,
        "total_stages": total_stages,
        "image_start_index": start_index + 1,
        "image_end_index": end_index,
        "images_in_stage": len(stage_samples),
        "real_images": sum(
            1 for _, label in stage_samples if label == 0
        ),
        "ai_generated_images": sum(
            1 for _, label in stage_samples if label == 1
        ),
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "history": history,
        "status": "completed",
    }

    save_json(
        stage_metrics_path,
        stage_metrics,
    )

    # Mark the stage completed only after its checkpoint and metrics
    # have been saved.
    progress["completed_batches"] = stage_number

    progress["status"] = (
        "completed"
        if stage_number == total_stages
        else "in_progress"
    )

    save_json(
        progress_path,
        progress,
    )

    print("\n" + "=" * 65)
    print(f"STAGE {stage_number} COMPLETED")
    print("=" * 65)

    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Stage metrics: {stage_metrics_path}")

    # -------------------------------------------------------------
    # Stop after one stage unless all stages are complete.
    # -------------------------------------------------------------

    if stage_number < total_stages:

        remaining = total_stages - stage_number

        print("\nTraining stopped after one batch as requested.")
        print(f"Completed batches: {stage_number}/{total_stages}")
        print(f"Remaining batches: {remaining}")

        print(
            "\nRun the same training command again to train "
            "the next 10,000 images."
        )

        return

    # -------------------------------------------------------------
    # Final test evaluation - only after all training stages.
    # -------------------------------------------------------------

    print("\n" + "=" * 65)
    print("ALL TRAINING STAGES COMPLETED")
    print("=" * 65)

    print("\nLoading best model from the final stage...")

    final_model = AutoModelForImageClassification.from_pretrained(
        str(best_model_dir)
    ).to(device)

    final_processor = AutoImageProcessor.from_pretrained(
        str(best_model_dir)
    )

    test_dataset = ManifestDataset(
        test_samples,
        final_processor,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_amp,
        persistent_workers=args.workers > 0,
    )

    print("\nEvaluating on the untouched test dataset...")

    test_metrics = evaluate(
        final_model,
        test_loader,
        device,
        use_amp,
    )

    print("\nFINAL TEST RESULTS")
    print("-" * 65)

    print(
        f"Test loss:      {test_metrics['loss']:.6f}"
    )

    print(
        f"Accuracy:       {test_metrics['accuracy'] * 100:.2f}%"
    )

    print(
        f"Precision:      {test_metrics['precision'] * 100:.2f}%"
    )

    print(
        f"Recall:         {test_metrics['recall'] * 100:.2f}%"
    )

    print(
        f"F1 score:       {test_metrics['f1'] * 100:.2f}%"
    )

    print("\nConfusion matrix:")
    print(
        np.asarray(
            test_metrics["confusion_matrix"]
        )
    )

    final_metrics = {
        "model": "SecuriSight ViT Real vs AI Generated",
        "starting_model": str(start_model_path),
        "total_training_images": total_images,
        "images_per_stage": args.batch_images,
        "completed_stages": total_stages,
        "validation_images": len(val_samples),
        "test_images": len(test_samples),
        "test_metrics": test_metrics,
        "status": "completed",
    }

    final_metrics_path = (
        output_dir / "final_metrics.json"
    )

    save_json(
        final_metrics_path,
        final_metrics,
    )

    print("\n" + "=" * 65)
    print("SECURISIGHT TRAINING FINISHED")
    print("=" * 65)

    print(f"Final model: {best_model_dir}")
    print(f"Final metrics: {final_metrics_path}")


if __name__ == "__main__":
    main()
