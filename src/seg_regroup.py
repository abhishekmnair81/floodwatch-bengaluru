"""Rebuild the Roboflow water-segmentation data with a split by SOURCE PHOTO (no photo in two splits).

Usage (project root):  python src/seg_regroup.py
Reads : data/raw/roboflow/flood_seg_1/{train,valid,test}/{images,labels}
Writes: data/seg_pack2/{train,valid,test}/{images,labels} + data.yaml   (single class: water)
"""
import argparse
import os
import random
import re
import shutil
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--raw", default="data/raw/roboflow/flood_seg_1")
ap.add_argument("--out", default="data/seg_pack2")
ap.add_argument("--val", type=float, default=0.15)
ap.add_argument("--test", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--water-class", default="2", help="class id of 'waterlogging' in the Roboflow labels")
a = ap.parse_args()

EXTS = (".jpg", ".jpeg", ".png", ".webp")


def source_name(fname):
    stem = os.path.splitext(fname)[0]
    return re.split(r"[._]jpg\.rf\.|\.rf\.", stem)[0]


items = []
for split in ("train", "valid", "test"):
    img_dir = os.path.join(a.raw, split, "images")
    lbl_dir = os.path.join(a.raw, split, "labels")
    if not os.path.isdir(img_dir):
        raise SystemExit(f"folder not found: {img_dir}")
    for f in sorted(os.listdir(img_dir)):
        if f.lower().endswith(EXTS):
            items.append((os.path.join(img_dir, f), os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt"), source_name(f)))

groups = defaultdict(list)
for it in items:
    groups[it[2]].append(it)
order = sorted(groups)
random.Random(a.seed).shuffle(order)

n = len(items)
split_of, filled = {}, {"test": 0, "valid": 0}
for g in order:
    if filled["test"] < a.test * n:
        s = "test"
    elif filled["valid"] < a.val * n:
        s = "valid"
    else:
        s = "train"
    split_of[g] = s
    if s in filled:
        filled[s] += len(groups[g])

if os.path.exists(a.out):
    shutil.rmtree(a.out)
stats = {s: {"images": 0, "sources": set(), "water_images": 0, "empty_images": 0, "polygons": 0} for s in ("train", "valid", "test")}
for g in order:
    s = split_of[g]
    os.makedirs(os.path.join(a.out, s, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, s, "labels"), exist_ok=True)
    for img, lbl, _ in groups[g]:
        name = os.path.basename(img)
        shutil.copy2(img, os.path.join(a.out, s, "images", name))
        kept = []
        if os.path.exists(lbl):
            for line in open(lbl):
                p = line.split()
                if len(p) >= 7 and p[0] == a.water_class:
                    kept.append("0 " + " ".join(p[1:]))
        with open(os.path.join(a.out, s, "labels", os.path.splitext(name)[0] + ".txt"), "w") as fh:
            fh.write("\n".join(kept) + ("\n" if kept else ""))
        st = stats[s]
        st["images"] += 1
        st["sources"].add(g)
        st["polygons"] += len(kept)
        st["water_images" if kept else "empty_images"] += 1

# safety check: no source photo may appear in two splits
for x, y in (("train", "valid"), ("train", "test"), ("valid", "test")):
    both = stats[x]["sources"] & stats[y]["sources"]
    assert not both, f"{len(both)} photos appear in both {x} and {y}"

yaml_path = os.path.join(a.out, "data.yaml")
with open(yaml_path, "w") as fh:
    fh.write(f"path: {os.path.abspath(a.out).replace(chr(92), '/')}\n")
    fh.write("train: train/images\nval: valid/images\ntest: test/images\n\nnc: 1\nnames:\n  0: water\n")

print(f"{'split':6} {'images':>7} {'photos':>7} {'with water':>11} {'empty':>6} {'polygons':>9}")
for s in ("train", "valid", "test"):
    st = stats[s]
    print(f"{s:6} {st['images']:7d} {len(st['sources']):7d} {st['water_images']:11d} {st['empty_images']:6d} {st['polygons']:9d}")
print(f"\nno photo appears in two splits (checked). wrote {yaml_path}")