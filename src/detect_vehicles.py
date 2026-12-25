"""Run pretrained YOLOv8 (COCO) on Bengaluru frames and check how well it finds vehicles.

Usage (project root, venv active):
    python src/detect_vehicles.py --split test --n 40
Outputs (in outputs/vehicles/):
    sheet_01.jpg ...     contact sheets of annotated images (look at these)
    detections.csv       one row per detected object
    crops/               one cropped image per detected vehicle (for the later vehicle-crop step)
"""
import argparse
import csv
import glob
import os
import random
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test", choices=["train", "val", "test"])
ap.add_argument("--n", type=int, default=40, help="number of random images (0 = all)")
ap.add_argument("--model", default="yolov8s.pt")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--out", default="outputs/vehicles")
a = ap.parse_args()

VEHICLES = {"bicycle", "car", "motorcycle", "bus", "truck"}
KEEP = VEHICLES | {"person"}
MARGIN = 0.15          # extra context around each crop (fraction of box size)
COLS, W, H, PER = 3, 640, 400, 9

if a.split == "train":
    files = sorted(glob.glob("data/cleaned/train/*.jpg"))
elif a.split == "test":
    files = sorted(glob.glob("data/cleaned/test/*.jpg"))
else:
    files = sorted(glob.glob("data/colab_pack/val/*/*.jpg"))
if not files:
    raise SystemExit(f"no images found for split '{a.split}'")
random.Random(a.seed).shuffle(files)
if a.n:
    files = files[:a.n]

os.makedirs(f"{a.out}/crops", exist_ok=True)
model = YOLO(a.model)
print(f"model {a.model} | {len(files)} images from '{a.split}' | conf {a.conf}")

rows, per_image, sheet_imgs = [], [], []
for idx, path in enumerate(files):
    res = model.predict(path, conf=a.conf, verbose=False)[0]
    img = cv2.imread(path)
    h, w = img.shape[:2]
    n_veh = 0
    for k in range(len(res.boxes)):
        name = res.names[int(res.boxes.cls[k])]
        if name not in KEEP:
            continue
        x1, y1, x2, y2 = [float(v) for v in res.boxes.xyxy[k]]
        conf = float(res.boxes.conf[k])
        rows.append({"image": os.path.basename(path), "class": name, "conf": round(conf, 3),
                     "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2)})
        if name in VEHICLES:
            n_veh += 1
            bw, bh = x2 - x1, y2 - y1
            cx1, cy1 = max(0, int(x1 - MARGIN * bw)), max(0, int(y1 - MARGIN * bh))
            cx2, cy2 = min(w, int(x2 + MARGIN * bw)), min(h, int(y2 + MARGIN * bh))
            if cx2 - cx1 >= 40 and cy2 - cy1 >= 40:
                stem = os.path.splitext(os.path.basename(path))[0]
                cv2.imwrite(f"{a.out}/crops/{stem}_{name}_{k:02d}.jpg", img[cy1:cy2, cx1:cx2])
    per_image.append(n_veh)
    ann = res.plot()
    ann = cv2.resize(ann, (W - 6, H - 6))
    cv2.rectangle(ann, (0, 0), (360, 36), (0, 0, 0), -1)
    cv2.putText(ann, f"{idx + 1}: {os.path.basename(path)[:26]}", (4, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    sheet_imgs.append(ann)

for s in range(0, len(sheet_imgs), PER):
    chunk = sheet_imgs[s:s + PER]
    nrows = (len(chunk) + COLS - 1) // COLS
    canvas = np.full((nrows * H, COLS * W, 3), 255, np.uint8)
    for n, im in enumerate(chunk):
        r, c = divmod(n, COLS)
        canvas[r * H + 3:r * H + H - 3, c * W + 3:c * W + W - 3] = im
    cv2.imwrite(f"{a.out}/sheet_{s // PER + 1:02d}.jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])

with open(f"{a.out}/detections.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["image", "class", "conf", "x1", "y1", "x2", "y2"])
    w.writeheader()
    w.writerows(rows)

cnt = Counter(r["class"] for r in rows)
with_veh = sum(1 for n in per_image if n > 0)
print("\n=== DETECTION SUMMARY ===")
print(f"images with at least one vehicle: {with_veh}/{len(files)} ({with_veh / len(files):.0%})")
print(f"average vehicles per image: {sum(per_image) / len(per_image):.2f}")
for k in sorted(cnt, key=cnt.get, reverse=True):
    print(f"  {k:12} {cnt[k]}")
print(f"\ncontact sheets: {a.out}/sheet_*.jpg")
print(f"crops saved   : {len(glob.glob(a.out + '/crops/*.jpg'))} files in {a.out}/crops")
