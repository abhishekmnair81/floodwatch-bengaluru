import os
import glob
import shutil
import cv2
import imagehash
from PIL import Image

RAW_DIR = "data/raw/frames"
CLEAN_DIR = "data/cleaned"
REJECT_DIR = "data/rejected"

BLUR_THRESHOLD = 60      # lower = blurrier. Tune after checking rejected/blur
DUP_DISTANCE = 5         # lower = stricter (only near-identical removed)

def blur_score(path):
    img = cv2.imread(path)
    if img is None:
        return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def phash(path):
    return imagehash.phash(Image.open(path))

def move(path, split, reason):
    dst = os.path.join(REJECT_DIR, reason, split)
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(path, os.path.join(dst, os.path.basename(path)))

def keep(path, split):
    dst = os.path.join(CLEAN_DIR, split)
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(path, os.path.join(dst, os.path.basename(path)))

# Process test first, so train images that look like test images get removed
kept_hashes = {"test": [], "train": []}
stats = {}

for split in ("test", "train"):
    files = sorted(glob.glob(os.path.join(RAW_DIR, split, "*.jpg")))
    s = {"total": len(files), "blur": 0, "dup": 0, "leak": 0, "kept": 0}

    for f in files:
        # 1. Blur check
        if blur_score(f) < BLUR_THRESHOLD:
            move(f, split, "blur")
            s["blur"] += 1
            continue

        h = phash(f)

        # 2. Duplicate within the same split
        if any(h - k <= DUP_DISTANCE for k in kept_hashes[split]):
            move(f, split, "duplicate")
            s["dup"] += 1
            continue

        # 3. Leak check: train image too similar to a test image
        if split == "train" and any(h - k <= DUP_DISTANCE for k in kept_hashes["test"]):
            move(f, split, "leak")
            s["leak"] += 1
            continue

        kept_hashes[split].append(h)
        keep(f, split)
        s["kept"] += 1

    stats[split] = s

print("\n=== CLEANING REPORT ===")
for split, s in stats.items():
    print(f"{split}: total {s['total']} | blurry {s['blur']} | "
          f"duplicates {s['dup']} | train-test leaks {s['leak']} | KEPT {s['kept']}")
print(f"\nTotal kept: {sum(s['kept'] for s in stats.values())}")