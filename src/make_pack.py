import csv
import os
import random
import shutil
from collections import Counter, defaultdict

OUT = "data/colab_pack"
CLASSES = ("safe", "risky", "unsafe")
MIN_VAL_PER_CLASS = 20
VAL_MIN_FRAC = 0.15
VAL_MAX_FRAC = 0.20
SEED = 42

rows = [r for r in csv.DictReader(open("labels/severity.csv", newline="", encoding="utf-8")) if r["label"] != "discard"]
train_rows = [r for r in rows if r["split"] == "train"]
test_rows = [r for r in rows if r["split"] == "test"]

# Group train rows strictly by whole video ID (prefix before last underscore)
by_video = defaultdict(list)
vid_counts = defaultdict(Counter)
for r in train_rows:
    vid = r["file"].rsplit("_", 1)[0]
    by_video[vid].append(r)
    vid_counts[vid][r["label"]] += 1

total_train = len(train_rows)
min_total = int(total_train * VAL_MIN_FRAC)
max_total = int(total_train * VAL_MAX_FRAC)
vids = sorted(by_video)

# Fixed-seed search: whole-video holdout in [15%, 20%] with >= MIN_VAL_PER_CLASS per class
rng = random.Random(SEED)
best_val_vids = None
best_score = None

for _ in range(20000):
    order = list(vids)
    rng.shuffle(order)
    chosen = []
    c_sum = Counter()
    n_sum = 0
    for v in order:
        vn = len(by_video[v])
        if n_sum + vn > max_total:
            continue
        chosen.append(v)
        c_sum.update(vid_counts[v])
        n_sum += vn
        if n_sum >= min_total and all(c_sum[c] >= MIN_VAL_PER_CLASS for c in CLASSES):
            target = 0.5 * (min_total + max_total)
            score = (min(c_sum[c] for c in CLASSES), -abs(n_sum - target))
            if best_score is None or score > best_score:
                best_score = score
                best_val_vids = sorted(chosen)
            break

if best_val_vids is None:
    raise RuntimeError(
        f"Could not find a whole-video val split in [{min_total}, {max_total}] "
        f"with >= {MIN_VAL_PER_CLASS} images per class."
    )

val_vids = set(best_val_vids)

if os.path.exists(OUT):
    shutil.rmtree(OUT)

counts = defaultdict(Counter)
for r in rows:
    if r["split"] == "test":
        part = "test"
    else:
        part = "val" if r["file"].rsplit("_", 1)[0] in val_vids else "train"
    dst = f"{OUT}/{part}/{r['label']}"
    os.makedirs(dst, exist_ok=True)
    shutil.copy2(f"data/cleaned/{r['split']}/{r['file']}", f"{dst}/{r['file']}")
    counts[part][r["label"]] += 1

for part in ("train", "val", "test"):
    tot = sum(counts[part].values())
    pct = f" ({100 * tot / total_train:.1f}% of original train)" if part == "val" else ""
    ordered = {c: counts[part][c] for c in CLASSES}
    print(f"{part:5s}: total={tot:3d} {ordered}{pct}")
print("validation videos:", sorted(val_vids))

for c in CLASSES:
    if counts["val"][c] < MIN_VAL_PER_CLASS:
        raise RuntimeError(f"Validation class '{c}' has only {counts['val'][c]} (< {MIN_VAL_PER_CLASS}).")

shutil.make_archive("data/floodwatch_pack", "zip", OUT)
print("created data/floodwatch_pack.zip")
