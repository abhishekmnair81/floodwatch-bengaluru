import csv
import shutil
from collections import Counter

shutil.copy("labels/severity.csv", "labels/severity_before_test_relabel.csv")
new = {r["file"]: r["label"] for r in csv.DictReader(open("labels/test_relabel.csv", newline=""))}
rows = list(csv.DictReader(open("labels/severity.csv", newline="")))

changed = 0
for r in rows:
    if r["split"] == "test" and r["file"] in new and r["label"] != new[r["file"]]:
        r["label"] = new[r["file"]]
        changed += 1

with open("labels/severity.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["split", "file", "label"])
    w.writeheader()
    w.writerows(rows)

print("changed", changed, "test labels")
print("new test counts:", dict(Counter(r["label"] for r in rows if r["split"] == "test")))