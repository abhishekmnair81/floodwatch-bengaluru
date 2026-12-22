import glob
import os
import shutil

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL = "openai/clip-vit-base-patch32"
CLEAN = "data/cleaned"
REJECT = "data/auto_rejected2"
THRESH = 0.55
BATCH = 16

GOOD = [
    "a flooded road with vehicles in water, seen from street level",
    "a waterlogged street with cars and bikes",
    "an underpass filled with water",
]
BAD = [
    "a person talking to the camera",
    "a news anchor in a studio",
    "an aerial drone view of a city",
    "a map or a chart with text",
    "a dry road with no water",
    "a close-up of a face",
]
PROMPTS = GOOD + BAD

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained(MODEL).to(device).eval()
proc = CLIPProcessor.from_pretrained(MODEL)

for split in ("test", "train"):
    files = sorted(glob.glob(f"{CLEAN}/{split}/*.jpg"))
    os.makedirs(f"{REJECT}/{split}", exist_ok=True)
    moved = 0
    for i in range(0, len(files), BATCH):
        batch = files[i:i + BATCH]
        imgs = [Image.open(f).convert("RGB") for f in batch]
        inputs = proc(text=PROMPTS, images=imgs, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            probs = model(**inputs).logits_per_image.softmax(dim=1).cpu()
        for f, p in zip(batch, probs):
            if float(p[:len(GOOD)].sum()) < THRESH:
                shutil.move(f, f"{REJECT}/{split}/{os.path.basename(f)}")
                moved += 1
        print(f"{split}: {min(i + BATCH, len(files))}/{len(files)}", end="\r")
    print(f"\n{split}: moved {moved} to {REJECT}/{split}, kept {len(files) - moved}")
    