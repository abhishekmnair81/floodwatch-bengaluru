import glob
import os
from collections import Counter

BASE = "data/raw/roboflow/flood_seg_1"   # use data/raw/roboflow if you didn't move the files
names = {0: "0", 1: "object", 2: "waterlogging"}

for split in ("train", "valid", "test"):
    files = glob.glob(os.path.join(BASE, split, "labels", "*.txt"))
    counts = Counter()
    empty = 0
    for f in files:
        lines = [l.strip() for l in open(f) if l.strip()]
        if not lines:
            empty += 1
        for l in lines:
            counts[int(l.split()[0])] += 1
    print(f"\n{split}: {len(files)} label files, {empty} empty")
    for k in sorted(counts):
        print(f"  class {k} ({names.get(k)}): {counts[k]} instances")