import argparse
import csv
from collections import defaultdict

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ap = argparse.ArgumentParser()
ap.add_argument("--new", required=True)
ap.add_argument("--split", required=True)
a = ap.parse_args()

old = {r["file"]: r["label"] for r in csv.DictReader(open("labels/severity.csv", newline="")) if r["split"] == a.split}
new = {r["file"]: r["label"] for r in csv.DictReader(open(a.new, newline=""))}
common = [f for f in new if f in old and new[f] != "discard" and old[f] != "discard"]
x = [old[f] for f in common]
y = [new[f] for f in common]

print(f"compared {len(common)} images")
print(f"agreement: {sum(p == q for p, q in zip(x, y)) / len(common):.1%}")
print(f"Cohen's kappa: {cohen_kappa_score(x, y):.3f}")
print("\nrows = labels in severity.csv, columns = the other labeler")
print(pd.crosstab(pd.Series(x, name="ref"), pd.Series(y, name="other")))

per = defaultdict(lambda: [0, 0])
for f, p, q in zip(common, x, y):
    per[f.rsplit("_", 1)[0]][0] += 1
    per[f.rsplit("_", 1)[0]][1] += (p == q)
print("\nagreement per video")
for v, (n, ok) in sorted(per.items(), key=lambda t: t[1][1] / t[1][0]):
    print(f"{v:14} {n:3} images  {ok / n:5.0%}")