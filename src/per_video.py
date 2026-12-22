import glob
import os
from collections import Counter

def ids(folder):
    c = Counter()
    for p in glob.glob(f"{folder}/*.jpg"):
        c[os.path.basename(p).rsplit("_", 1)[0]] += 1
    return c

for split in ("train", "test"):
    raw = ids(f"data/raw/frames/{split}")
    clean = ids(f"data/cleaned/{split}")
    print(f"\n=== {split} ===  video | raw | cleaned | lost")
    for v in sorted(raw, key=lambda x: clean[x] - raw[x]):
        print(f"{v:14} {raw[v]:4} {clean[v]:4} {raw[v]-clean[v]:4}")
        