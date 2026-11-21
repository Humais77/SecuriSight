from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    get_cosine_schedule_with_warmup,
)

ImageFile.LOAD_TRUNCATED_IMAGES = False
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
DEFAULT_MANIFEST = DATA / "manifest.csv"
DEFAULT_START = ROOT / "outputs" / "vit-real-vs-ai-v2"
DEFAULT_OUTPUT = ROOT / "outputs" / "vit-real-vs-ai-v3"
LABELS = {"real": 0, "ai_generated": 1}
ID2LABEL = {0: "REAL", 1: "AI_GENERATED"}
LABEL2ID = {"REAL": 0, "AI_GENERATED": 1}
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ManifestDataset(Dataset):
    def __init__(self, manifest_path, split, processor):
        self.processor = processor
        self.samples = []
        with manifest_path.open("r", newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                if row.get("split") != split:
                    continue
                label_name = row.get("label", "").strip().lower()
                if label_name not in LABELS:
                    raise ValueError(f"Unknown label in manifest: {label_name!r}")
                image_path = Path(row["path"])
                if not image_path.is_file():
                    raise FileNotFoundError(f"Manifest image path does not exist: {image_path}")
                self.samples.append((image_path, LABELS[label_name]))
        self.samples.sort(key=lambda item: str(item[0]).casefold())
        counts = {name: sum(y == label for _, y in self.samples) for name, label in LABELS.items()}
        if not all(counts.values()):
            raise RuntimeError(f"Both classes must exist in {split}; counts={counts}")
        print(f"{split}: {counts}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                pixels = self.processor(images=im, return_tensors="pt")["pixel_values"].squeeze(0)
        except Exception as exc:
            raise RuntimeError(f"Cannot load {path}: {exc}") from exc
        return pixels, torch.tensor(label, dtype=torch.long)


@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    ys, preds, probs, losses = [], [], [], []
    loss_fn = torch.nn.CrossEntropyLoss()
    for x, y in tqdm(loader, desc="Evaluate", leave=False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits = model(pixel_values=x).logits
            loss = loss_fn(logits, y)
        p = torch.softmax(logits.float(), dim=1)[:, 1]
        ys.extend(y.cpu().tolist())
        preds.extend(logits.argmax(1).cpu().tolist())
        probs.extend(p.cpu().tolist())
        losses.append(float(loss.item()))

    precision, recall, f1, _ = precision_recall_fscore_support(
        ys, preds, average="binary", pos_label=1, zero_division=0
    )
    result = {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(ys, preds)),
        "precision_ai_generated": float(precision),
        "recall_ai_generated": float(recall),
        "f1_ai_generated": float(f1),
        "macro_f1": float(precision_recall_fscore_support(ys, preds, average="macro", zero_division=0)[2]),
        "classification_report": classification_report(
            ys, preds, labels=[0, 1], target_names=["REAL", "AI_GENERATED"], output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(ys, preds, labels=[0, 1]).tolist(),
        "confusion_matrix_labels_order": ["REAL", "AI_GENERATED"],
        "n_images": len(ys),
    }
    if len(set(ys)) == 2:
        result["roc_auc"] = float(roc_auc_score(ys, probs))
        result["pr_auc_average_precision"] = float(average_precision_score(ys, probs))
    return result


def main():
    p = argparse.ArgumentParser(description="Fine-tune v2 ViT checkpoint on prepared SecuriSight dataset.")
    p.add_argument("--start-model", type=Path, default=DEFAULT_START)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                   help="CSV produced by prepare_dataset.py (contains split,label,path columns).")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--gradient-accumulation", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.08)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cuda", "cpu", "mps"], default="cuda",
                   help="Compute device. Use 'cpu' if no CUDA GPU is available.")
    p.add_argument("--resume-training", action="store_true",
                   help="Resume interrupted v3 training from output-dir/last_checkpoint.pt.")
    args = p.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation < 1 or args.lr <= 0:
        p.error("epochs, batch-size and gradient-accumulation must be positive; lr must be > 0.")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available. Pass --device cpu (or run in Colab with a GPU runtime).")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but not available.")
    if args.device == "cpu" and torch.cuda.is_available():
        print("Note: CUDA is available but --device cpu was requested. Training on CPU.")

    seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    amp = device.type == "cuda"
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    start = args.start_model.expanduser().resolve()
    out = args.output_dir.expanduser().resolve()
    if start == out:
        raise ValueError("Output directory must differ from the v2 starting model.")
    if not (start / "config.json").exists():
        raise FileNotFoundError(f"v2 config missing: {start}")

    processor = AutoImageProcessor.from_pretrained(str(start))
    model = AutoModelForImageClassification.from_pretrained(str(start))
    mapping = {int(k): str(v).upper() for k, v in model.config.id2label.items()}
    if mapping != ID2LABEL:
        raise ValueError(f"Label mapping mismatch. Expected {ID2LABEL}, got {mapping}. Verify v2 label order.")
    model.config.id2label, model.config.label2id = ID2LABEL, LABEL2ID
    model.to(device)

    manifest = args.manifest.expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}. Run prepare_dataset.py first.")
    train_ds = ManifestDataset(manifest, "train", processor)
    val_ds = ManifestDataset(manifest, "val", processor)
    test_ds = ManifestDataset(manifest, "test", processor)

    loader_kwargs = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                         persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    out.mkdir(parents=True, exist_ok=True)

    start_epoch, best_val, best_epoch, no_improve, history = 0, float("inf"), 0, 0, []
    last_path = out / "last_checkpoint.pt"
    if args.resume_training:
        if not last_path.exists():
            raise FileNotFoundError(f"No interrupted checkpoint at {last_path}")
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_val, best_epoch = state["best_val"], state["best_epoch"]
        no_improve, history = state["no_improve"], state["history"]
        print(f"Resuming at epoch {start_epoch + 1}")

    started = time.time()
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running, seen = 0.0, 0
        bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for step, (x, y) in enumerate(bar):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(pixel_values=x).logits
                loss = loss_fn(logits, y) / args.gradient_accumulation
            scaler.scale(loss).backward()
            is_update = ((step + 1) % args.gradient_accumulation == 0) or (step + 1 == len(train_loader))
            if is_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            running += float(loss.item()) * args.gradient_accumulation
            seen += 1
            bar.set_postfix(loss=f"{running / max(1, seen):.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        train_loss = running / max(1, seen)
        val_metrics = evaluate(model, val_loader, device, amp)
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "validation": val_metrics})

        improved = val_metrics["loss"] < best_val
        if improved:
            best_val, best_epoch, no_improve = val_metrics["loss"], epoch + 1, 0
            best_dir = out / "best_model"
            model.save_pretrained(best_dir, safe_serialization=True)
            processor.save_pretrained(best_dir)
            (best_dir / "labels.json").write_text(json.dumps(ID2LABEL, indent=2))
        else:
            no_improve += 1

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_val": best_val,
            "best_epoch": best_epoch,
            "no_improve": no_improve,
            "history": history,
            "seed": args.seed,
        }
        torch.save(checkpoint, last_path)
        print(
            f"Epoch {epoch + 1}: train_loss={train_loss:.4f}, val_loss={val_metrics['loss']:.4f}, "
            f"val_acc={val_metrics['accuracy']:.4f}, best_epoch={best_epoch}"
        )

        if args.patience > 0 and no_improve >= args.patience:
            print(f"Early stopping after {args.patience} non-improving epochs.")
            break

    if best_epoch == 0:
        raise RuntimeError("No best checkpoint was saved.")

    best_dir = out / "best_model"
    best_model = AutoModelForImageClassification.from_pretrained(str(best_dir)).to(device)
    test_metrics = evaluate(best_model, test_loader, device, amp)

    report = {
        "starting_checkpoint": str(start),
        "output_dir": str(out),
        "manifest": str(manifest),
        "best_model_dir": str(best_dir),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "epochs_requested": args.epochs,
        "best_epoch": best_epoch,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "effective_batch_size": args.batch_size * args.gradient_accumulation,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "train_images": len(train_ds),
        "validation_images": len(val_ds),
        "test_images": len(test_ds),
        "history": history,
        "test": test_metrics,
        "elapsed_seconds": round(time.time() - started, 2),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {"best_model": str(best_dir), "test": {k: v for k, v in test_metrics.items() if k != "classification_report"}},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()