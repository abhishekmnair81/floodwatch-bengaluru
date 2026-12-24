import csv
import os
import random
import shutil
from collections import Counter, defaultdict

OUT = "data/colab_pack"
CLASSES = ["safe", "risky", "unsafe"]
MIN_VAL_PER_CLASS = 20
MIN_VAL_VIDEOS = 4
TARGET_VAL_FRACTION = 0.15
MAX_VAL_FRACTION = 0.25
MIN_TRAIN_PER_CLASS = 60
TRIALS = 5000
SEED = 42


def video_of(name):
    return name.rsplit("_", 1)[0]


rows = [r for r in csv.DictReader(open("labels/severity.csv", newline="")) if r["label"] in CLASSES]
train_rows = [r for r in rows if r["split"] == "train"]
test_rows = [r for r in rows if r["split"] == "test"]

by_video = defaultdict(list)
for r in train_rows:
    by_video[video_of(r["file"])].append(r)
vc = {v: Counter(x["label"] for x in rs) for v, rs in by_video.items()}
class_total = Counter(r["label"] for r in train_rows)
total_train = len(train_rows)

rng = random.Random(SEED)
vids = sorted(by_video)
best = None
for _ in range(TRIALS):
    order = vids[:]
    rng.shuffle(order)
    val, cnt = set(), Counter()
    for v in order:
        if all(cnt[c] >= MIN_VAL_PER_CLASS for c in CLASSES) and len(val) >= MIN_VAL_VIDEOS:
            break
        val.add(v)
        cnt.update(vc[v])
    n_val = sum(cnt.values())
    if not all(cnt[c] >= MIN_VAL_PER_CLASS for c in CLASSES):
        continue
    if n_val > MAX_VAL_FRACTION * total_train:
        continue
    if any(class_total[c] - cnt[c] < MIN_TRAIN_PER_CLASS for c in CLASSES):
        continue
    score = abs(n_val - TARGET_VAL_FRACTION * total_train)
    if best is None or score < best[0]:
        best = (score, set(val), Counter(cnt))

if best is None:
    print("ERROR: no validation split satisfies the rules.")
    print("Train class totals:", dict(class_total))
    print("Send me this output and the result of src/label_by_video.py.")
    raise SystemExit(1)

_, val_vids, _ = best

if os.path.exists(OUT):
    shutil.rmtree(OUT)

counts = defaultdict(Counter)
missing = 0
for r in rows:
    if r["split"] == "test":
        part = "test"
    else:
        part = "val" if video_of(r["file"]) in val_vids else "train"
    src = f"data/cleaned/{r['split']}/{r['file']}"
    if not os.path.exists(src):
        missing += 1
        continue
    dst = f"{OUT}/{part}/{r['label']}"
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(src, f"{dst}/{r['file']}")
    counts[part][r["label"]] += 1

print("\n=== PACK COUNTS ===")
for part in ("train", "val", "test"):
    c = counts[part]
    print(f"{part:6} total {sum(c.values()):4} | " + " | ".join(f"{k} {c[k]}" for k in CLASSES))
print("validation videos:", sorted(val_vids))
if missing:
    print(f"WARNING: {missing} labeled images were missing from data/cleaned and were skipped")

stock_train = Counter(r["label"] for r in train_rows if r["file"].startswith("stock"))
if stock_train:
    print("\nstock/phone images in train:", dict(stock_train))

tv = defaultdict(Counter)
for r in test_rows:
    tv[r["label"]][video_of(r["file"])] += 1
for c in CLASSES:
    if tv[c]:
        top, n = tv[c].most_common(1)[0]
        share = n / sum(tv[c].values())
        if share > 0.6:
            print(f"WARNING: {share:.0%} of test '{c}' images come from one video ({top})")

shutil.make_archive("data/floodwatch_pack", "zip", OUT)
print("\ncreated data/floodwatch_pack.zip")