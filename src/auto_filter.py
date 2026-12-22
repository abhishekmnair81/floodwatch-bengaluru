import csv
import glob
import os
import shutil

import torch
from PIL import Image, ImageDraw
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch32"
SPLITS = ["train", "test"]
CLEAN = "data/cleaned"
REJECT = "data/auto_rejected"
THRESH = 0.50
BATCH = 16

GOOD = [
    "a flooded road with vehicles in water",
    "a waterlogged street with cars and bikes",
    "an underpass filled with water",
    "a road covered with rain water",
]
BAD = [
    "a news anchor in a studio",
    "a news graphic with text and a banner",
    "a map or a chart",
    "a dry road with traffic and no water",
    "a close-up of a person's face",
    "a screenshot with a logo",
]
PROMPTS = GOOD + BAD

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained(MODEL).to(device).eval()
proc = CLIPProcessor.from_pretrained(MODEL)

os.makedirs(REJECT, exist_ok=True)
rows, rejected = [], {s: [] for s in SPLITS}

for split in SPLITS:
    files = sorted(glob.glob(f"{CLEAN}/{split}/*.jpg"))
    for i in range(0, len(files), BATCH):
        batch = files[i:i + BATCH]
        imgs = [Image.open(f).convert("RGB") for f in batch]
        inputs = proc(text=PROMPTS, images=imgs, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            probs = model(**inputs).logits_per_image.softmax(dim=1).cpu()
        for f, p in zip(batch, probs):
            good = float(p[:len(GOOD)].sum())
            best_bad = BAD[int(p[len(GOOD):].argmax())]
            rows.append([split, os.path.basename(f), round(good, 3), best_bad])
            if good < THRESH:
                rejected[split].append((f, good))
        print(f"{split}: {min(i + BATCH, len(files))}/{len(files)}", end="\r")
    print()

with open("docs/auto_filter_scores.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["split", "file", "good_score", "top_bad_label"])
    w.writerows(rows)

for split in SPLITS:
    out = os.path.join(REJECT, split)
    os.makedirs(out, exist_ok=True)
    items = rejected[split]
    for n in range(0, len(items), 30):
        sheet = Image.new("RGB", (6 * 220, 5 * 150), "white")
        d = ImageDraw.Draw(sheet)
        for j, (f, g) in enumerate(items[n:n + 30]):
            im = Image.open(f).convert("RGB")
            im.thumbnail((210, 125))
            x, y = (j % 6) * 220, (j // 6) * 150
            sheet.paste(im, (x + 5, y + 2))
            d.text((x + 5, y + 130), f"{os.path.basename(f)[:26]} {g:.2f}", fill="black")
        sheet.save(os.path.join(REJECT, f"review_{split}_{n // 30 + 1}.jpg"))
    for f, _ in items:
        shutil.move(f, os.path.join(out, os.path.basename(f)))

print("\n=== AUTO FILTER REPORT ===")
for split in SPLITS:
    left = len(glob.glob(f"{CLEAN}/{split}/*.jpg"))
    print(f"{split}: rejected {len(rejected[split])} | kept {left}")
print("Review sheets: data/auto_rejected/review_*.jpg")