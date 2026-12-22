import glob
import os
import shutil

import imagehash
from PIL import Image

CLEAN = "data/cleaned"
MOVE_IDS = {"21jyIeYuMms", "cCGG7onOvis", "EPh8BVOrCXc", "wEI_7tVZ59k", "orA32zEx9W4"}
LEAK_DIST = 8

os.makedirs(f"{CLEAN}/test", exist_ok=True)
moved = 0
for vid in MOVE_IDS:
    for p in glob.glob(f"{CLEAN}/train/{vid}_*.jpg"):
        shutil.move(p, f"{CLEAN}/test/{os.path.basename(p)}")
        moved += 1
print("moved to test:", moved)

test_hashes = [imagehash.phash(Image.open(p)) for p in glob.glob(f"{CLEAN}/test/*.jpg")]
os.makedirs("data/rejected/leak/train", exist_ok=True)
leaks = 0
for p in glob.glob(f"{CLEAN}/train/*.jpg"):
    h = imagehash.phash(Image.open(p))
    if any(h - t <= LEAK_DIST for t in test_hashes):
        shutil.move(p, f"data/rejected/leak/train/{os.path.basename(p)}")
        leaks += 1
print("train frames removed as too similar to test:", leaks)