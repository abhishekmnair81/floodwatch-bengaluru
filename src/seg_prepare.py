"""Prepare data/seg_pack/ for YOLOv8 water segmentation training.

- Uses Roboflow flood_seg_1 ONLY (Kaggle excluded: 10/10 aerial/drone, size/mask issues).
- Keeps Roboflow's original train / valid / test split (copies files, never symlinks).
- Maps class 2 ('waterlogging') -> single class 0 ('water').
- Drops classes 0 and 1 (mixed water/noise and non-water corner polygons).
- Keeps truly empty label files as valid NEGATIVE examples (no water).
- Excludes ambiguous images that ONLY had dropped classes 0/1 (no class 2) so
  real flooded roads are NOT mislabeled as dry negatives.
- Writes data/seg_pack/data.yaml and data/seg_pack/prepare_summary.json.
"""

import json
import shutil
from pathlib import Path

ROBOFLOW_DIR = Path("data/raw/roboflow/flood_seg_1")
OUT_DIR = Path("data/seg_pack")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SRC_WATER_CLASS = 2
DST_WATER_CLASS = 0


def main() -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    stats = {}
    for split in ("train", "valid", "test"):
        src_img_dir = ROBOFLOW_DIR / split / "images"
        src_lbl_dir = ROBOFLOW_DIR / split / "labels"
        dst_img_dir = OUT_DIR / split / "images"
        dst_lbl_dir = OUT_DIR / split / "labels"
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        n_water = 0
        n_neg = 0
        n_excluded_01 = 0
        n_polys = 0

        for ip in sorted(p for p in src_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
            lp = src_lbl_dir / (ip.stem + ".txt")
            raw = lp.read_text(encoding="utf-8", errors="ignore").strip() if lp.is_file() else ""

            if not raw:
                # Truly empty label file -> valid negative
                shutil.copy2(ip, dst_img_dir / ip.name)
                (dst_lbl_dir / f"{ip.stem}.txt").write_text("", encoding="utf-8")
                n_neg += 1
                continue

            water_lines = []
            for line in raw.splitlines():
                parts = line.strip().split()
                if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
                    continue
                cls_id = int(float(parts[0]))
                if cls_id == SRC_WATER_CLASS:
                    water_lines.append(f"{DST_WATER_CLASS} " + " ".join(parts[1:]))

            if not water_lines:
                # Contained only dropped classes 0/1 -> exclude instead of creating a false negative
                n_excluded_01 += 1
                continue

            shutil.copy2(ip, dst_img_dir / ip.name)
            (dst_lbl_dir / f"{ip.stem}.txt").write_text("\n".join(water_lines) + "\n", encoding="utf-8")
            n_water += 1
            n_polys += len(water_lines)

        stats[split] = {
            "total": n_water + n_neg,
            "water_images": n_water,
            "empty_negatives": n_neg,
            "excluded_only_cls01": n_excluded_01,
            "water_polygons": n_polys,
        }
        print(
            f"{split:5s}: total={n_water + n_neg:4d} | water={n_water:4d} ({n_polys} polys) | "
            f"empty_neg={n_neg:3d} | excluded_only_01={n_excluded_01:2d}"
        )

    data_yaml = (
        f"path: {OUT_DIR.resolve().as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n"
        "\n"
        "nc: 1\n"
        "names: ['water']\n"
    )
    (OUT_DIR / "data.yaml").write_text(data_yaml, encoding="utf-8")

    summary = {
        "source": "Roboflow flood_seg_1 ONLY (Kaggle excluded)",
        "policy": "class 2 -> 0 ('water'); empty files kept as negatives; images with ONLY classes 0/1 excluded",
        "splits": stats,
    }
    (OUT_DIR / "prepare_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {OUT_DIR / 'data.yaml'} and {OUT_DIR / 'prepare_summary.json'}")


if __name__ == "__main__":
    main()
