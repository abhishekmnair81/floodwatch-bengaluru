import csv
import os

CSV = "labels/severity.csv"
rows = list(csv.DictReader(open(CSV, newline="")))
keep = [r for r in rows if os.path.exists(f"data/cleaned/{r['split']}/{r['file']}")]

with open(CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["split", "file", "label"])
    w.writeheader()
    w.writerows(keep)

print(f"removed {len(rows) - len(keep)} orphan rows, {len(keep)} labels left")