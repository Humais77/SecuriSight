from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support, roc_auc_score, average_precision_score
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from transformers import AutoImageProcessor, AutoModelForImageClassification

LABELS={"real":0,"ai_generated":1}
EXTS={".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"}
DEFAULT_MANIFEST=Path("data/processed/manifest.csv")

class TestSet(Dataset):
    def __init__(self, processor, manifest=None, split="test", root=None):
        self.items=[]
        if manifest is not None:
            with manifest.open("r",newline="",encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    if row.get("split") == split:
                        name=row.get("label","").strip().lower()
                        if name not in LABELS: raise ValueError(f"Unknown label: {name!r}")
                        path=Path(row["path"])
                        if not path.is_file(): raise FileNotFoundError(f"Missing manifest image: {path}")
                        self.items.append((path,LABELS[name]))
        elif root is not None:
            for cls,label in LABELS.items():
                d=root/cls
                if d.exists(): self.items += [(p,label) for p in d.rglob("*") if p.is_file() and p.suffix.lower() in EXTS]
        self.items.sort(key=lambda x:str(x[0]).casefold())
        if not self.items: raise RuntimeError("No test images found.")
        if {y for _,y in self.items}!={0,1}: raise RuntimeError("Test split must contain both classes.")
        self.processor=processor
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        p,y=self.items[i]
        with Image.open(p) as im:
            x=self.processor(images=im.convert("RGB"),return_tensors="pt")["pixel_values"].squeeze(0)
        return x,y,str(p)

@torch.no_grad()
def predict(model_dir, batch_size, workers, manifest=None, test_dir=None):
    processor=AutoImageProcessor.from_pretrained(str(model_dir))
    model=AutoModelForImageClassification.from_pretrained(str(model_dir)).cuda().eval()
    ds=TestSet(processor,manifest=manifest,split="test",root=test_dir)
    loader=DataLoader(ds,batch_size=batch_size,shuffle=False,num_workers=workers,pin_memory=True)
    ytrue,pred,prob,paths=[],[],[],[]
    for x,y,ps in tqdm(loader,desc=model_dir.name):
        with torch.autocast("cuda",dtype=torch.float16):
            logits=model(pixel_values=x.cuda(non_blocking=True)).logits
        ytrue.extend(y.numpy().tolist()); pred.extend(logits.argmax(1).cpu().tolist())
        prob.extend(torch.softmax(logits.float(),dim=1)[:,1].cpu().tolist()); paths.extend(ps)
    metrics={
        "n_images":len(ytrue),"accuracy":float(accuracy_score(ytrue,pred)),
        "classification_report":classification_report(ytrue,pred,labels=[0,1],target_names=["REAL","AI_GENERATED"],output_dict=True,zero_division=0),
        "confusion_matrix":confusion_matrix(ytrue,pred,labels=[0,1]).tolist(),
    }
    if len(set(ytrue))==2:
        metrics["roc_auc"]=float(roc_auc_score(ytrue,prob))
        metrics["pr_auc_average_precision"]=float(average_precision_score(ytrue,prob))
    return ytrue,pred,prob,paths,metrics

def main():
    p=argparse.ArgumentParser(description="Compare v2 and v3 on exactly the same processed test split.")
    p.add_argument("--v2-model",type=Path,default=Path("outputs/vit-real-vs-ai-v2"))
    p.add_argument("--v3-model",type=Path,default=Path("outputs/vit-real-vs-ai-v3/best_model"))
    p.add_argument("--manifest",type=Path,default=DEFAULT_MANIFEST)
    p.add_argument("--test-dir",type=Path,default=None,help="Legacy class-folder test set; overrides manifest if supplied.")
    p.add_argument("--output-dir",type=Path,default=Path("reports/v2_vs_v3"))
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--workers",type=int,default=2)
    a=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError("CUDA GPU not available.")
    out=a.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    results={}
    reference_y=None
    for name,model in [("v2",a.v2_model.resolve()),("v3",a.v3_model.resolve())]:
        y,pred,prob,paths,metrics=predict(model,a.batch_size,a.workers,manifest=None if a.test_dir else a.manifest.resolve(),test_dir=a.test_dir.resolve() if a.test_dir else None)
        if reference_y is None: reference_y=y
        elif y!=reference_y: raise RuntimeError("Models did not evaluate the same ordered test examples.")
        results[name]={"model":str(model),**metrics}
        with (out/f"{name}_predictions.csv").open("w",newline="",encoding="utf-8") as f:
            w=csv.writer(f); w.writerow(["path","true_label","predicted_label","probability_ai_generated","correct"])
            for path,yt,yp,pr in zip(paths,y,pred,prob):
                w.writerow([path,"AI_GENERATED" if yt else "REAL","AI_GENERATED" if yp else "REAL",f"{pr:.6f}",yt==yp])
    summary={"manifest":str(a.manifest.resolve()) if not a.test_dir else None,"test_dir":str(a.test_dir.resolve()) if a.test_dir else None,"results":results,
             "note":"Both models were evaluated on the same ordered test files. Do not use this test set to tune training hyperparameters."}
    (out/"comparison.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps({k:{m:v for m,v in val.items() if m not in {"classification_report","model"}} for k,val in results.items()},indent=2))
    print(f"Saved comparison to {out}")

if __name__=="__main__":
    main()
