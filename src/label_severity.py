import csv
import glob
import os
import random
import time
from collections import Counter

import cv2

CLEAN_DIR = "data/cleaned"
OUT_CSV = "labels/severity.csv"
KEYS = {ord("1"): "safe", ord("2"): "risky", ord("3"): "unsafe", ord("0"): "discard"}
QUIET_SECONDS = 0.4
STREAK_LIMIT = 15       # after this many identical labels, the tool locks
TRAIN_TARGET = 900      # stop after this many non-discard train labels
COLORS = {"safe": (0, 200, 0), "risky": (0, 200, 255), "unsafe": (0, 0, 255), "discard": (150, 150, 150)}

os.makedirs("labels", exist_ok=True)

done, order = {}, []
if os.path.exists(OUT_CSV):
    with open(OUT_CSV, newline="") as f:
        for row in csv.DictReader(f):
            k = (row["split"], row["file"])
            done[k] = row["label"]
            order.append(k)

confirm_at = len(order)     # labels before this point do not count toward a streak


def save():
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "file", "label"])
        for k in order:
            w.writerow([k[0], k[1], done[k]])


def streak():
    recent = order[min(confirm_at, len(order)):]
    if not recent:
        return 0
    last = done[recent[-1]]
    n = 0
    for k in reversed(recent):
        if done[k] != last:
            break
        n += 1
    return n


test_items = [("test", os.path.basename(p)) for p in sorted(glob.glob(f"{CLEAN_DIR}/test/*.jpg"))]
train_items = [("train", os.path.basename(p)) for p in sorted(glob.glob(f"{CLEAN_DIR}/train/*.jpg"))]
random.Random(42).shuffle(train_items)          # fixed seed, so resuming keeps the same order
items = test_items + train_items

last_label = None
i = 0
while i < len(items):
    key = items[i]
    if key in done:
        i += 1
        continue

    n_train = sum(1 for (s, _), v in done.items() if s == "train" and v != "discard")
    if key[0] == "train" and n_train >= TRAIN_TARGET:
        print(f"Reached {TRAIN_TARGET} train labels. Stopping.")
        break

    img = cv2.imread(os.path.join(CLEAN_DIR, key[0], key[1]))
    if img is None:
        i += 1
        continue
    h, w = img.shape[:2]
    img = cv2.resize(img, (int(w * 720 / h), 720))

    counts = Counter(v for (s, _), v in done.items() if s == key[0])
    vid = key[1].rsplit("_", 1)[0]
    locked = streak() >= STREAK_LIMIT
    cv2.putText(img, f"{key[0]} {i + 1}/{len(items)} | safe {counts['safe']} risky {counts['risky']} "
                     f"unsafe {counts['unsafe']} | {vid}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(img, "1 safe  2 risky  3 unsafe  0 discard  b back  q quit",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if last_label:
        cv2.putText(img, f"previous image: {last_label}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS[last_label], 2)
    if locked:
        cv2.putText(img, f"LOCKED: {streak()} x '{done[order[-1]]}' in a row. Press a different label,",
                    (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(img, "or press c if this image really is the same.",
                    (10, 148), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imshow("Label severity", img)

    # a held-down key keeps sending events, so wait until the keyboard has been quiet
    quiet_since = time.time()
    while time.time() - quiet_since < QUIET_SECONDS:
        if cv2.waitKey(20) != -1:
            quiet_since = time.time()

    k = cv2.waitKey(0) & 0xFF
    if k == ord("q"):
        break
    if k == ord("b"):
        if order:
            last = order.pop()
            del done[last]
            i = items.index(last)
            last_label = None
            save()
        continue
    if k == ord("c") and locked:
        confirm_at = len(order)
        continue
    if k in KEYS:
        if locked and KEYS[k] == done[order[-1]]:
            continue                     # same label again while locked: refused
        done[key] = KEYS[k]
        last_label = KEYS[k]
        order.append(key)
        save()
        i += 1

cv2.destroyAllWindows()
save()
for split in ("test", "train"):
    c = Counter(l for (s, _), l in done.items() if s == split)
    print(split, dict(c))