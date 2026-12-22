import csv
from collections import Counter

rows = list(csv.DictReader(open("labels/severity.csv", newline="")))
for split in ("test", "train"):
    c = Counter(r["label"] for r in rows if r["split"] == split)
    print(split, dict(c))