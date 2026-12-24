"""Frozen pretrained embeddings + logistic regression for the 3 flood-severity classes.

Usage (from the project root, venv active):
    python src/embed_classify.py --backbone clip
    python src/embed_classify.py --backbone dinov2
Optional: --hf-id openai/clip-vit-large-patch14   (a bigger model, slower, often better)
"""
import argparse
import json
import os
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

warnings.filterwarnings("ignore", category=FutureWarning)

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", choices=["clip", "dinov2"], default="clip")
ap.add_argument("--hf-id", default=None, help="override the default Hugging Face model id")
ap.add_argument("--data", default="data/colab_pack")
ap.add_argument("--out", default="outputs/classifier")
ap.add_argument("--batch", type=int, default=32)
a = ap.parse_args()

HF_ID = a.hf_id or {"clip": "openai/clip-vit-base-patch32", "dinov2": "facebook/dinov2-small"}[a.backbone]
CLASSES = ["risky", "safe", "unsafe"]          # same alphabetical order as ImageFolder
EXTS = (".jpg", ".jpeg", ".png", ".webp")
device = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(a.out, exist_ok=True)
cache_dir = Path(a.out) / "embeddings"
cache_dir.mkdir(parents=True, exist_ok=True)
tag = HF_ID.replace("/", "_")


def list_split(split):
    files, labels = [], []
    for ci, c in enumerate(CLASSES):
        for p in sorted((Path(a.data) / split / c).iterdir()):
            if p.suffix.lower() in EXTS:
                files.append(str(p))
                labels.append(ci)
    return files, np.array(labels)


print(f"Backbone: {a.backbone} ({HF_ID}) on {device}")
if a.backbone == "clip":
    model = CLIPModel.from_pretrained(HF_ID).to(device).eval()
    proc = CLIPProcessor.from_pretrained(HF_ID)

    @torch.no_grad()
    def embed(images):
        px = proc(images=images, return_tensors="pt")["pixel_values"].to(device)
        vision_out = model.vision_model(pixel_values=px)
        return model.visual_projection(vision_out.pooler_output)
else:
    model = AutoModel.from_pretrained(HF_ID).to(device).eval()
    proc = AutoImageProcessor.from_pretrained(HF_ID)

    @torch.no_grad()
    def embed(images):
        px = proc(images=images, return_tensors="pt")["pixel_values"].to(device)
        hs = model(pixel_values=px).last_hidden_state
        return torch.cat([hs[:, 0], hs[:, 1:].mean(dim=1)], dim=1)   # CLS + mean of patch tokens


def get_features(split):
    cache = cache_dir / f"{tag}_{split}.npz"
    files, y = list_split(split)
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        if list(d["files"]) == files:
            return d["X"], y, files
    feats = []
    for i in range(0, len(files), a.batch):
        imgs = [Image.open(f).convert("RGB") for f in files[i:i + a.batch]]
        f = embed(imgs).float()
        feats.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        print(f"  {split}: {min(i + a.batch, len(files))}/{len(files)}", end="\r")
    print()
    X = np.concatenate(feats)
    np.savez(cache, X=X, files=np.array(files, dtype=object))
    return X, y, files


Xtr, ytr, _ = get_features("train")
Xva, yva, _ = get_features("val")
Xte, yte, fte = get_features("test")
print("shapes:", Xtr.shape, Xva.shape, Xte.shape)

ids = [0, 1, 2]
best = None
print("\nC        val_macro_f1")
for C in [0.01, 0.1, 1, 10, 100]:
    clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced")
    clf.fit(Xtr, ytr)
    f1 = f1_score(yva, clf.predict(Xva), labels=ids, average="macro", zero_division=0)
    print(f"{C:<8} {f1:.4f}")
    if best is None or f1 > best[0]:
        best = (f1, C, clf)
val_f1, C, clf = best
print(f"\nSelected C={C} by VALIDATION macro-F1 = {val_f1:.4f}")

pred = clf.predict(Xte)
acc = float(np.mean(pred == yte))
mf1 = float(f1_score(yte, pred, labels=ids, average="macro", zero_division=0))
print("\n===== TEST (3 classes) =====")
print(classification_report(yte, pred, labels=ids, target_names=CLASSES, digits=3, zero_division=0))
print("confusion matrix (rows=true, cols=pred):", CLASSES)
print(confusion_matrix(yte, pred, labels=ids))

# two-class view: passable (safe + risky) vs not passable (unsafe), from the same predictions
bt, bp = (yte == 2).astype(int), (pred == 2).astype(int)
bin_acc = float(np.mean(bt == bp))
bin_f1 = float(f1_score(bt, bp, average="macro", zero_division=0))
print(f"\n===== TEST (2 classes: passable vs unsafe) =====\naccuracy {bin_acc:.3f} | macro-F1 {bin_f1:.3f}")

vids = np.array([Path(f).name.rsplit("_", 1)[0] for f in fte])
print("\nper-video test accuracy (3 classes)")
per = []
for v in sorted(set(vids), key=lambda v: np.mean(pred[vids == v] == yte[vids == v])):
    m = vids == v
    per.append({"video": v, "images": int(m.sum()), "accuracy": round(float(np.mean(pred[m] == yte[m])), 3)})
    print(f"  {v:14} {int(m.sum()):3d} images  {per[-1]['accuracy']:.3f}")

with open(Path(a.out) / f"embed_results_{a.backbone}.json", "w") as f:
    json.dump({"hf_id": HF_ID, "C": C, "val_macro_f1": val_f1, "test_accuracy": acc, "test_macro_f1": mf1,
               "test_2class_accuracy": bin_acc, "test_2class_macro_f1": bin_f1, "per_video": per}, f, indent=2)
print(f"\nSaved {Path(a.out) / ('embed_results_' + a.backbone + '.json')}")