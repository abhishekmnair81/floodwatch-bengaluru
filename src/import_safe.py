import csv
import glob
import os
import shutil

from PIL import Image

SRC = "data/raw/stock"
OUT = "data/cleaned/train"
CSV = "labels/severity.csv"
LABEL = "safe"
GROUP = 15

os.makedirs(OUT, exist_ok=True)
os.makedirs(f"{SRC}/imported", exist_ok=True)

files = sorted(p for p in glob.glob(f"{SRC}/*") if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
start = len(glob.glob(f"{OUT}/stock*.jpg"))
new_rows = []
for n, p in enumerate(files):
    idx = start + n
    name = f"stock{idx // GROUP:02d}_{idx % GROUP:04d}.jpg"
    img = Image.open(p).convert("RGB")
    img.thumbnail((1280, 1280))
    img.save(f"{OUT}/{name}", quality=92)
    new_rows.append({"split": "train", "file": name, "label": LABEL})
    shutil.move(p, f"{SRC}/imported/{os.path.basename(p)}")

with open(CSV, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["split", "file", "label"])
    w.writerows(new_rows)
print(f"imported {len(new_rows)} images as '{LABEL}'")