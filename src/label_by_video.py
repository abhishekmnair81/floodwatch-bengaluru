import csv
from collections import Counter, defaultdict

d = defaultdict(Counter)
for r in csv.DictReader(open("labels/severity.csv", newline="")):
    d[(r["split"], r["file"].rsplit("_", 1)[0])][r["label"]] += 1
for (split, vid), c in sorted(d.items()):
    print(split, vid, dict(c))