import glob
import os
import shutil

import cv2
import imagehash
from PIL import Image

RAW = "data/raw/frames"
CLEAN = "data/cleaned"
REJECT = "data/rejected"
BLUR_MIN = 60
DUP_DIST = 5

# videos you already cleaned earlier: skipped here
OLD_IDS = {
    "regELC2Zv-c", "o7EfokEbYTE", "eyoCUFw67oU", "1D1vvrrmBc4", "wleotNBEVQ8",
    "PX0rEqRxbjU", "OFgY-GTww-8", "_uOIZ8MroTo", "BcxN7t8HV90", "yK47QAp654I",
    "wEI_7tVZ59k", "w3nECpqUbkE", "i4r54x55CF0", "22HSC2Z62cI",
}
SKIP_IDS = {"y_SMWFXbcHM", "prSokqfkmVs"}

def vid_of(path):
    return os.path.basename(path).rsplit("_", 1)[0]

def blur(path):
    img = cv2.imread(path)
    if img is None:
        return 0
    return cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()

def reject(path, split, why):
    d = os.path.join(REJECT, why, split)
    os.makedirs(d, exist_ok=True)
    shutil.copy2(path, os.path.join(d, os.path.basename(path)))

# hashes of everything already cleaned
hashes = {"train": [], "test": []}
for split in hashes:
    for p in glob.glob(f"{CLEAN}/{split}/*.jpg"):
        hashes[split].append(imagehash.phash(Image.open(p)))

report = {}
for split in ("test", "train"):          # test first
    os.makedirs(f"{CLEAN}/{split}", exist_ok=True)
    files = [f for f in sorted(glob.glob(f"{RAW}/{split}/*.jpg"))
             if vid_of(f) not in OLD_IDS and vid_of(f) not in SKIP_IDS]
    s = dict(total=len(files), blur=0, dup=0, leak=0, kept=0)
    for f in files:
        if blur(f) < BLUR_MIN:
            reject(f, split, "blur"); s["blur"] += 1; continue
        h = imagehash.phash(Image.open(f))
        if any(h - k <= DUP_DIST for k in hashes[split]):
            reject(f, split, "duplicate"); s["dup"] += 1; continue
        if split == "train" and any(h - k <= DUP_DIST for k in hashes["test"]):
            reject(f, split, "leak"); s["leak"] += 1; continue
        hashes[split].append(h)
        shutil.copy2(f, f"{CLEAN}/{split}/{os.path.basename(f)}")
        s["kept"] += 1
    report[split] = s

print("\n=== CLEAN NEW VIDEOS ===")
for split, s in report.items():
    print(f"{split}: new frames {s['total']} | blurry {s['blur']} | "
          f"duplicates {s['dup']} | leaks {s['leak']} | ADDED {s['kept']}")