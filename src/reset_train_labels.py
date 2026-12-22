import csv
import shutil

shutil.copy("labels/severity.csv", "labels/severity_before_reset.csv")
rows = [r for r in csv.DictReader(open("labels/severity.csv", newline="")) if r["split"] == "test"]
with open("labels/severity.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["split", "file", "label"])
    w.writeheader()
    w.writerows(rows)
print("kept", len(rows), "test labels; train labels cleared")