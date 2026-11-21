from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageFile
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support, roc_auc_score,
                             ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay)
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification

ImageFile.LOAD_TRUNCATED_IMAGES = False
LABELS = {"real": 0, "ai_generated": 1}
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
DEFAULT_MANIFEST = Path("data/processed/manifest.csv")

class EvalDataset(Dataset):
    def __init__(self, processor, manifest=None, split="test", root=None):
        self.samples = []
        if manifest is not None:
            with manifest.open("r", newline="", encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    if row.get("split") == split:
                        label_name = row.get("label", "").strip().lower()
                        if label_name not in LABELS:
                            raise ValueError(f"Unknown label in manifest: {label_name!r}")
                        path = Path(row["path"])
                        if not path.is_file():
                            raise FileNotFoundError(f"Missing image from manifest: {path}")
                        self.samples.append((path, LABELS[label_name]))
        elif root is not None:
            for cls, label in LABELS.items():
                folder = root / cls
                if folder.exists():
                    self.samples += [(p, label) for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
        self.samples.sort(key=lambda x: str(x[0]).casefold())
        if not self.samples:
            raise RuntimeError("No images found for evaluation. Check manifest and split.")
        if {y for _, y in self.samples} != {0, 1}:
            raise RuntimeError("Evaluation data must contain both classes.")
        self.processor = processor

    def __len__(self): return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        with Image.open(path) as im:
            x = self.processor(images=im.convert("RGB"), return_tensors="pt")["pixel_values"].squeeze(0)
        return x, y, str(path)

@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description="Evaluate a saved ViT model on a split (default: test).")
    p.add_argument("--model", type=Path, default=Path("outputs/vit-real-vs-ai-v3/best_model"))
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--data-dir", type=Path, default=None, help="Legacy class-folder dataset; overrides manifest if supplied.")
    p.add_argument("--output-dir", type=Path, default=Path("reports/evaluation"))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU not available.")
    model_path, out = args.model.resolve(), args.output_dir.resolve()
    manifest = args.manifest.resolve()
    out.mkdir(parents=True, exist_ok=True)
    processor = AutoImageProcessor.from_pretrained(str(model_path))
    model = AutoModelForImageClassification.from_pretrained(str(model_path)).cuda().eval()
    ds = EvalDataset(processor, manifest=None if args.data_dir else manifest, split=args.split, root=args.data_dir.resolve() if args.data_dir else None)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
    ys, preds, probs, paths = [], [], [], []
    for x,y,batch_paths in tqdm(loader, desc="Evaluating"):
        x = x.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(pixel_values=x).logits
        prob = torch.softmax(logits.float(), dim=1)[:,1]
        ys.extend(y.numpy().tolist()); preds.extend(logits.argmax(1).cpu().tolist())
        probs.extend(prob.cpu().tolist()); paths.extend(batch_paths)
    report = {
        "model": str(model_path), "manifest": str(manifest) if not args.data_dir else None, "split": args.split, "n_images": len(ys),
        "accuracy": float(accuracy_score(ys,preds)),
        "classification_report": classification_report(ys,preds,labels=[0,1],target_names=["REAL","AI_GENERATED"],output_dict=True,zero_division=0),
        "confusion_matrix": confusion_matrix(ys,preds,labels=[0,1]).tolist(),
        "confusion_matrix_labels_order": ["REAL","AI_GENERATED"],
    }
    if len(set(ys)) == 2:
        report["roc_auc"] = float(roc_auc_score(ys,probs))
        report["pr_auc_average_precision"] = float(average_precision_score(ys,probs))
    (out / "metrics.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    with (out / "predictions.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["path","true_label","predicted_label","probability_ai_generated","correct"])
        for path,y,pred,prob in zip(paths,ys,preds,probs):
            w.writerow([path, "AI_GENERATED" if y else "REAL",
                        "AI_GENERATED" if pred else "REAL", f"{prob:.6f}", y==pred])
    disp=ConfusionMatrixDisplay(confusion_matrix=np.array(report["confusion_matrix"]),display_labels=["REAL","AI_GENERATED"])
    disp.plot(values_format="d"); plt.tight_layout(); plt.savefig(out/"confusion_matrix.png",dpi=160); plt.close()
    if len(set(ys))==2:
        from sklearn.metrics import RocCurveDisplay, PrecisionRecallDisplay
        RocCurveDisplay.from_predictions(ys,probs); plt.tight_layout(); plt.savefig(out/"roc_curve.png",dpi=160); plt.close()
        PrecisionRecallDisplay.from_predictions(ys,probs); plt.tight_layout(); plt.savefig(out/"precision_recall_curve.png",dpi=160); plt.close()
    print(json.dumps({k:v for k,v in report.items() if k!="classification_report"},indent=2))
    print(f"Saved evaluation files to {out}")

if __name__ == "__main__":
    main()
