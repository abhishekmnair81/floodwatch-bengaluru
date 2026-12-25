"""Check whether the same source photo appears in train and in valid/test of the Roboflow segmentation pack.

Roboflow names files like  <original-name>_jpg.rf.<hash>.jpg . Augmented copies and
re-exports keep the original name, so a shared original name = the same photo.

Usage (project root):
    python src/seg_leak_check.py
    python src/seg_leak_check.py --pack data/seg_pack
"""
import argparse
import os
import re
from collections import Counter

ap = argparse.ArgumentParser()
ap.add_argument("--pack", default="data/seg_pack")
ap.add_argument("--out", default="outputs/segmentation")
a = ap.parse_args()


def source_name(fname):
    stem = os.path.splitext(fname)[0]
    return re.split(r"[._]jpg\.rf\.|\.rf\.", stem)[0]


def list_images(split):
    d = os.path.join(a.pack, split, "images")
    if not os.path.isdir(d):
        raise SystemExit(f"folder not found: {d}")
    return sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))


train = list_images("train")
train_sources = Counter(source_name(f) for f in train)
print(f"train: {len(train)} files from {len(train_sources)} different source photos "
      f"({len(train) / max(1, len(train_sources)):.1f} copies per photo)")

os.makedirs(a.out, exist_ok=True)
leaky = []
for split in ("valid", "test"):
    files = list_images(split)
    own = Counter(source_name(f) for f in files)
    bad = [f for f in files if source_name(f) in train_sources]
    dup_inside = sum(n - 1 for n in own.values() if n > 1)
    print(f"\n{split}: {len(files)} files from {len(own)} source photos")
    print(f"  files whose photo is ALSO in train: {len(bad)} ({len(bad) / max(1, len(files)):.0%})")
    print(f"  extra copies inside {split} itself : {dup_inside}")
    leaky += [f"{split}/{f}" for f in bad]

with open(os.path.join(a.out, "leaky_files.txt"), "w") as fh:
    fh.write("\n".join(leaky))
print(f"\nwrote {len(leaky)} file names to {os.path.join(a.out, 'leaky_files.txt')}")
print("Exact same-photo leaks only. Re-exported or cropped versions with new names are not caught.")