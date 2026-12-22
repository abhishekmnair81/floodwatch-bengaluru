import glob
import os
import shutil
from collections import defaultdict

CLEAN = "data/cleaned"
OUT = "data/capped_out"
CAP = {"train": 80, "test": 50}   # max frames kept per video

for split, cap in CAP.items():
    groups = defaultdict(list)
    for p in sorted(glob.glob(f"{CLEAN}/{split}/*.jpg")):
        groups[os.path.basename(p).rsplit("_", 1)[0]].append(p)

    os.makedirs(f"{OUT}/{split}", exist_ok=True)
    kept = 0
    for vid, files in groups.items():
        if len(files) > cap:
            # keep evenly spaced frames across the whole video
            keep = {files[int(i * len(files) / cap)] for i in range(cap)}
        else:
            keep = set(files)
        for f in files:
            if f not in keep:
                shutil.move(f, f"{OUT}/{split}/{os.path.basename(f)}")
        kept += len(keep)
        print(f"{split} {vid}: {len(files)} -> {len(keep)}")
    print(f"== {split} total kept: {kept}\n")