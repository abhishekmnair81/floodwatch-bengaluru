import csv
import os
import random

import cv2
import numpy as np

VIDEOS = ["22HSC2Z62cI", "ucZLixqRhH8", "wEI_7tVZ59k", "uSYdqMFmAwY"]
W, H, COLS, ROWS = 320, 180, 4, 3

rows = list(csv.DictReader(open("labels/severity.csv", newline="")))
os.makedirs("outputs/audit", exist_ok=True)
random.seed(1)

for v in VIDEOS:
    items = [r for r in rows if r["split"] == "test" and r["file"].startswith(v)]
    pick = random.sample(items, min(len(items), COLS * ROWS))
    canvas = np.full((ROWS * H, COLS * W, 3), 255, np.uint8)
    for i, r in enumerate(pick):
        img = cv2.imread(f"data/cleaned/test/{r['file']}")
        if img is None:
            continue
        img = cv2.resize(img, (W - 4, H - 4))
        cv2.putText(img, r["label"], (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        rr, c = divmod(i, COLS)
        canvas[rr * H + 2:rr * H + H - 2, c * W + 2:c * W + W - 2] = img
    cv2.imwrite(f"outputs/audit/{v}.jpg", canvas)
    print(v, len(items), "labeled")