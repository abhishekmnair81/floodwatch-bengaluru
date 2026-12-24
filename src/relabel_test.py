import argparse
import csv
import glob
import os
import random
import time
from collections import Counter

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--split", required=True, choices=["train", "test"])
ap.add_argument("--n", type=int, default=0, help="random sample size (0 = all)")
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=7)
a = ap.parse_args()

KEYS = {ord("1"): "safe", ord("2"): "risky", ord("3"): "unsafe", ord("0"): "discard"}
CLEAN = f"data/cleaned/{a.split}"

ref = {r["file"]: r["label"] for r in csv.DictReader(open("labels/severity.csv", newline="")) if r["split"] == a.split}
done = {}
if os.path.exists(a.out):
    done = {r["file"]: r["label"] for r in csv.DictReader(open(a.out, newline=""))}

files = sorted(f for f in (os.path.basename(p) for p in glob.glob(f"{CLEAN}/*.jpg"))
               if ref.get(f) not in (None, "discard"))
random.Random(a.seed).shuffle(files)
if a.n:
    files = files[:a.n]


def save():
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "label"])
        for k, v in done.items():
            w.writerow([k, v])


i = 0
while i < len(files):
    name = files[i]
    if name in done:
        i += 1
        continue
    img = cv2.imread(os.path.join(CLEAN, name))
    h, w = img.shape[:2]
    img = cv2.resize(img, (int(w * 720 / h), 720))
    cv2.putText(img, f"{len(done)}/{len(files)}   1 safe  2 risky  3 unsafe  0 discard  q quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.imshow("Blind labeling", img)
    quiet = time.time()
    while time.time() - quiet < 0.4:
        if cv2.waitKey(20) != -1:
            quiet = time.time()
    k = cv2.waitKey(0) & 0xFF
    if k == ord("q"):
        break
    if k in KEYS:
        done[name] = KEYS[k]
        save()
        i += 1

cv2.destroyAllWindows()
save()
print(Counter(done.values()))