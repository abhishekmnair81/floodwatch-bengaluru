import csv
import os
import random

import cv2
import numpy as np

CSV = "labels/severity.csv"
W, H, COLS, ROWS = 240, 135, 8, 6

groups = {}
for r in csv.DictReader(open(CSV, newline="")):
    groups.setdefault((r["split"], r["label"]), []).append(r["file"])

os.makedirs("outputs/audit", exist_ok=True)
random.seed(0)
for (split, label), files in groups.items():
    pick = random.sample(files, min(len(files), COLS * ROWS))
    canvas = np.full((ROWS * H, COLS * W, 3), 255, np.uint8)
    for i, f in enumerate(pick):
        img = cv2.imread(f"data/cleaned/{split}/{f}")
        if img is None:
            continue
        img = cv2.resize(img, (W - 4, H - 4))
        r, c = divmod(i, COLS)
        canvas[r * H + 2:r * H + H - 2, c * W + 2:c * W + W - 2] = img
    cv2.imwrite(f"outputs/audit/{split}_{label}.jpg", canvas)
    print(split, label, len(files), "->", len(pick), "shown")