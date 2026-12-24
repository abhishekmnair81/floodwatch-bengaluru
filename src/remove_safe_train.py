import csv
import shutil

shutil.copy("labels/severity.csv", "labels/severity_bad_train.csv")
rows = list(csv.DictReader(open("labels/severity.csv", newline="")))
keep = [r for r in rows if not (r["split"] == "train" and r["label"] == "safe")]
with open("labels/severity.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["split", "file", "label"])
    w.writeheader()
    w.writerows(keep)
print(f"removed {len(rows) - len(keep)} train safe labels, kept {len(keep)}")