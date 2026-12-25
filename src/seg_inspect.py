"""Phase 1 inspection for floodwatch-bengaluru water segmentation.

Inspects:
  1. Roboflow flood_seg_1 ({train,valid,test}): image/negative counts, polygon
     counts per class, malformed/bbox-only lines, image sizes.
  2. Roboflow split leakage via perceptual hash (imagehash.phash, dist <= 5).
  3. Kaggle flood_segmentation ({Image,Mask}): pairing, size match, np.unique
     and white pixel share on 5 sample masks (+ overall summary).
  4. Generates contact sheets in outputs/segmentation/inspect/:
       - roboflow_polygons_12.jpg
       - kaggle_masks_12.jpg
       - kaggle_raw_10.jpg
     and writes inspect_summary.json.

Does NOT modify any existing files in data/raw/, data/cleaned/, labels/, or src/.
"""

import csv
import json
import math
import os
import random
from collections import Counter
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SEED = 42
ROBOFLOW_DIR = Path("data/raw/roboflow/flood_seg_1")
KAGGLE_DIR = Path("data/raw/kaggle/flood_segmentation")
OUT_DIR = Path("outputs/segmentation/inspect")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
WATER_CLASS = 2
PHASH_THRESH = 5


def load_font(size: int = 15):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def parse_yolo_seg_file(lbl_path: Path):
    """Return list of (cls_id, coords_float_list, is_valid_poly)."""
    if not lbl_path.is_file():
        return []
    text = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    items = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        is_poly = len(coords) >= 6 and len(coords) % 2 == 0
        items.append((cls_id, coords, is_poly))
    return items


def draw_rf_overlay(img_path: Path, lbl_path: Path) -> tuple[Image.Image, str]:
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    items = parse_yolo_seg_file(lbl_path)
    n_water = 0
    n_other = 0
    for cls_id, coords, is_poly in items:
        if not is_poly:
            # bbox fallback outline in yellow
            cx, cy, bw, bh = coords[:4]
            x0, y0 = (cx - bw / 2) * w, (cy - bh / 2) * h
            x1, y1 = (cx + bw / 2) * w, (cy + bh / 2) * h
            odraw.rectangle([x0, y0, x1, y1], outline=(255, 255, 0, 220), width=3)
            if cls_id == WATER_CLASS:
                n_water += 1
            else:
                n_other += 1
            continue
        pts = [(coords[i] * w, coords[i + 1] * h) for i in range(0, len(coords), 2)]
        if cls_id == WATER_CLASS:
            odraw.polygon(pts, fill=(0, 180, 255, 100), outline=(0, 255, 255, 240))
            n_water += 1
        else:
            odraw.polygon(pts, fill=(255, 60, 60, 70), outline=(255, 80, 80, 230))
            n_other += 1
    blended = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    tag = f"water:{n_water} other:{n_other}"
    return blended, tag


def draw_kaggle_overlay(img_path: Path, mask_path: Path) -> tuple[Image.Image, float]:
    img = np.array(Image.open(img_path).convert("RGB"))
    mask = np.array(Image.open(mask_path).convert("L"))
    if mask.shape[:2] != img.shape[:2]:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    fg = mask >= 128
    white_pct = 100.0 * float(fg.mean())
    out = img.copy().astype(np.float32)
    cyan = np.array([0.0, 200.0, 255.0], dtype=np.float32)
    out[fg] = 0.55 * out[fg] + 0.45 * cyan
    return Image.fromarray(out.astype(np.uint8)), white_pct


def make_grid(title: str, tiles: list[tuple[Image.Image, str]], out_path: Path, cols: int = 4, tw: int = 340, th: int = 230) -> None:
    rows = math.ceil(len(tiles) / cols)
    pad, cap_h, hdr_h = 10, 32, 40
    cw = cols * tw + (cols + 1) * pad
    ch = hdr_h + rows * (th + cap_h + pad) + pad
    canvas = Image.new("RGB", (cw, ch), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    font = load_font(13)
    hfont = load_font(19)
    draw.text((pad, 9), title, fill=(255, 255, 255), font=hfont)
    for idx, (im, label) in enumerate(tiles):
        r, c = idx // cols, idx % cols
        x = pad + c * (tw + pad)
        y = hdr_h + pad + r * (th + cap_h + pad)
        copy_im = im.copy()
        copy_im.thumbnail((tw, th))
        ox = x + (tw - copy_im.width) // 2
        oy = y + (th - copy_im.height) // 2
        canvas.paste(copy_im, (ox, oy))
        draw.rectangle([x, y, x + tw, y + th], outline=(90, 90, 90), width=1)
        draw.text((x + 2, y + th + 4), label[:46], fill=(230, 230, 230), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # Check library versions & GPU
    import torch
    env_info = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "opencv": cv2.__version__,
    }
    try:
        import ultralytics
        env_info["ultralytics"] = ultralytics.__version__
    except ImportError:
        env_info["ultralytics"] = None

    print("=== ENVIRONMENT ===")
    print(json.dumps(env_info, indent=2))

    # 1. Inspect Roboflow
    print("\n=== 1. ROBOFLOW flood_seg_1 ===")
    rf_stats = {}
    rf_hashes = {}
    rf_positive_pool = []
    rf_negative_pool = []
    total_poly_per_class = Counter()
    total_bbox_only_per_class = Counter()

    for split in ("train", "valid", "test"):
        img_dir = ROBOFLOW_DIR / split / "images"
        lbl_dir = ROBOFLOW_DIR / split / "labels"
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

        n_missing_lbl = 0
        n_empty_file = 0
        n_only_dropped = 0
        n_has_water = 0
        poly_counts = Counter()
        bbox_counts = Counter()
        hashes = {}

        for p in imgs:
            lp = lbl_dir / (p.stem + ".txt")
            if not lp.is_file():
                n_missing_lbl += 1
                rf_negative_pool.append((split, p, lp))
            else:
                raw_txt = lp.read_text(encoding="utf-8", errors="ignore").strip()
                if not raw_txt:
                    n_empty_file += 1
                    rf_negative_pool.append((split, p, lp))
                else:
                    items = parse_yolo_seg_file(lp)
                    has_w = False
                    for cls_id, _, is_poly in items:
                        if is_poly:
                            poly_counts[cls_id] += 1
                            total_poly_per_class[cls_id] += 1
                        else:
                            bbox_counts[cls_id] += 1
                            total_bbox_only_per_class[cls_id] += 1
                        if cls_id == WATER_CLASS:
                            has_w = True
                    if has_w:
                        n_has_water += 1
                        rf_positive_pool.append((split, p, lp))
                    else:
                        n_only_dropped += 1
                        rf_negative_pool.append((split, p, lp))
            with Image.open(p) as im:
                hashes[p.name] = imagehash.phash(im.convert("RGB"))

        rf_hashes[split] = hashes
        n_neg = n_missing_lbl + n_empty_file + n_only_dropped
        rf_stats[split] = {
            "total_images": len(imgs),
            "images_with_water": n_has_water,
            "negative_images": n_neg,
            "negative_breakdown": {
                "missing_label_file": n_missing_lbl,
                "empty_label_file": n_empty_file,
                "only_dropped_classes_0_1": n_only_dropped,
            },
            "polygons_per_class": {str(k): int(v) for k, v in sorted(poly_counts.items())},
            "bbox_only_per_class": {str(k): int(v) for k, v in sorted(bbox_counts.items())},
        }
        print(
            f"  {split:5s}: total={len(imgs):4d} | water={n_has_water:4d} | "
            f"neg={n_neg:3d} (missing={n_missing_lbl}, empty={n_empty_file}, only_0_1={n_only_dropped}) | "
            f"polys={dict(sorted(poly_counts.items()))} | bbox_only={dict(sorted(bbox_counts.items()))}"
        )

    print(f"  TOTAL polygons per class : {dict(sorted(total_poly_per_class.items()))}")
    print(f"  TOTAL bbox-only per class: {dict(sorted(total_bbox_only_per_class.items()))}")

    # 2. Leakage check (phash distance <= 5)
    print(f"\n=== 2. ROBOFLOW PHASH LEAKAGE CHECK (dist <= {PHASH_THRESH}) ===")
    train_names = list(rf_hashes["train"].keys())
    train_arr = np.array([rf_hashes["train"][n].hash.flatten() for n in train_names], dtype=np.uint8)
    valid_names = list(rf_hashes["valid"].keys())
    valid_arr = np.array([rf_hashes["valid"][n].hash.flatten() for n in valid_names], dtype=np.uint8)

    def count_matches(src_hashes: dict, ref_arr: np.ndarray, exclude_self: bool = False):
        names = list(src_hashes.keys())
        leaked_5 = 0
        exact_0 = 0
        min_dists = []
        for idx, name in enumerate(names):
            h_vec = src_hashes[name].hash.flatten().astype(np.uint8)
            dists = np.count_nonzero(ref_arr != h_vec, axis=1)
            if exclude_self:
                dists[idx] = 999
            md = int(dists.min()) if len(dists) else 999
            min_dists.append(md)
            if md <= PHASH_THRESH:
                leaked_5 += 1
            if md == 0:
                exact_0 += 1
        return leaked_5, exact_0, len(names), min_dists

    v_leak, v_exact, v_n, _ = count_matches(rf_hashes["valid"], train_arr)
    t_leak, t_exact, t_n, _ = count_matches(rf_hashes["test"], train_arr)
    tv_leak, tv_exact, _, _ = count_matches(rf_hashes["test"], valid_arr)
    tr_dup, tr_exact, tr_n, _ = count_matches(rf_hashes["train"], train_arr, exclude_self=True)

    leakage = {
        "phash_threshold": PHASH_THRESH,
        "valid_in_train_le5": v_leak,
        "valid_in_train_exact0": v_exact,
        "valid_total": v_n,
        "valid_in_train_pct": round(100.0 * v_leak / max(v_n, 1), 2),
        "test_in_train_le5": t_leak,
        "test_in_train_exact0": t_exact,
        "test_total": t_n,
        "test_in_train_pct": round(100.0 * t_leak / max(t_n, 1), 2),
        "test_in_valid_le5": tv_leak,
        "test_in_valid_exact0": tv_exact,
        "train_internal_dup_le5": tr_dup,
        "train_internal_exact0": tr_exact,
    }
    print(f"  valid near-dups in train (dist <= 5): {v_leak}/{v_n} ({leakage['valid_in_train_pct']:.1f}%) [exact dist=0: {v_exact}]")
    print(f"  test  near-dups in train (dist <= 5): {t_leak}/{t_n} ({leakage['test_in_train_pct']:.1f}%) [exact dist=0: {t_exact}]")
    print(f"  test  near-dups in valid (dist <= 5): {tv_leak}/{t_n} ({100.0*tv_leak/max(t_n,1):.1f}%) [exact dist=0: {tv_exact}]")
    print(f"  train internal near-dups (dist <= 5): {tr_dup}/{tr_n} ({100.0*tr_dup/max(tr_n,1):.1f}%) [exact dist=0: {tr_exact}]")

    # 3. Kaggle flood_segmentation
    print("\n=== 3. KAGGLE flood_segmentation ===")
    k_img_dir = KAGGLE_DIR / "Image"
    k_msk_dir = KAGGLE_DIR / "Mask"
    k_imgs = sorted(p for p in k_img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    k_msks = {p.stem: p for p in k_msk_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    paired = [(p, k_msks[p.stem]) for p in k_imgs if p.stem in k_msks]
    missing_masks = [p.name for p in k_imgs if p.stem not in k_msks]

    size_mismatches = []
    white_shares = []
    non_binary_count = 0
    for ip, mp in paired:
        with Image.open(ip) as im, Image.open(mp) as mk:
            if im.size != mk.size:
                size_mismatches.append((ip.name, im.size, mk.size))
            arr = np.array(mk.convert("L"))
            uniq = np.unique(arr)
            if not set(uniq.tolist()).issubset({0, 255}):
                non_binary_count += 1
            white_shares.append(float((arr >= 128).mean()))

    sample5 = rng.sample(paired, min(5, len(paired)))
    sample5_info = []
    print(f"  Images: {len(k_imgs)} | Masks: {len(k_msks)} | Paired: {len(paired)} | Missing masks: {len(missing_masks)}")
    print(f"  Size mismatches: {len(size_mismatches)} | Non-strictly-{{0,255}} masks: {non_binary_count}")
    print(f"  Mean white-pixel share (>=128) across all {len(white_shares)} masks: {100*np.mean(white_shares):.2f}% (min={100*np.min(white_shares):.2f}%, max={100*np.max(white_shares):.2f}%)")
    print("  5 sample masks:")
    for ip, mp in sample5:
        arr = np.array(Image.open(mp).convert("L"))
        uniq = np.unique(arr)
        wp = 100.0 * float((arr >= 128).mean())
        info = {
            "mask_file": mp.name,
            "shape": list(arr.shape),
            "n_unique": int(len(uniq)),
            "unique_preview": uniq[:12].tolist() if len(uniq) > 12 else uniq.tolist(),
            "white_pct_ge128": round(wp, 2),
        }
        sample5_info.append(info)
        print(f"    {mp.name:12s}: shape={arr.shape} | n_unique={len(uniq)} preview={info['unique_preview']} | white(>=128)={wp:.2f}%")

    meta_path = KAGGLE_DIR / "metadata.csv"
    if meta_path.is_file():
        with open(meta_path, newline="", encoding="utf-8") as f:
            reader = list(csv.reader(f))
        print(f"  metadata.csv: {len(reader)} lines | header={reader[0] if reader else []} | row1={reader[1] if len(reader)>1 else []}")

    # 4. Contact sheets
    print("\n=== 4. GENERATING CONTACT SHEETS ===")
    rng.shuffle(rf_positive_pool)
    rng.shuffle(rf_negative_pool)
    rf_sample = rf_positive_pool[:10] + rf_negative_pool[:2]
    if len(rf_sample) < 12:
        rf_sample = (rf_positive_pool + rf_negative_pool)[:12]
    rf_tiles = []
    for split, ip, lp in rf_sample:
        vis, tag = draw_rf_overlay(ip, lp)
        rf_tiles.append((vis, f"{split}/{ip.name[:22]} | {tag}"))
    rf_sheet = OUT_DIR / "roboflow_polygons_12.jpg"
    make_grid("Roboflow flood_seg_1 — 12 Samples (cyan=water class 2, red=dropped 0/1)", rf_tiles, rf_sheet, cols=4)
    print(f"  Saved {rf_sheet}")

    k12 = rng.sample(paired, min(12, len(paired)))
    k12_tiles = []
    for ip, mp in k12:
        vis, wp = draw_kaggle_overlay(ip, mp)
        k12_tiles.append((vis, f"{ip.name} | mask={wp:.1f}%"))
    k12_sheet = OUT_DIR / "kaggle_masks_12.jpg"
    make_grid("Kaggle Flood Area Segmentation — 12 Samples with Mask Overlay", k12_tiles, k12_sheet, cols=4)
    print(f"  Saved {k12_sheet}")

    k10 = rng.sample(paired, min(10, len(paired)))
    k10_tiles = []
    for ip, _ in k10:
        k10_tiles.append((Image.open(ip).convert("RGB"), ip.name))
    k10_sheet = OUT_DIR / "kaggle_raw_10.jpg"
    make_grid("Kaggle Flood Area Segmentation — 10 Random Raw Images (for viewpoint check)", k10_tiles, k10_sheet, cols=5)
    print(f"  Saved {k10_sheet}")

    summary = {
        "env": env_info,
        "roboflow": rf_stats,
        "roboflow_total_polys_per_class": {str(k): int(v) for k, v in sorted(total_poly_per_class.items())},
        "roboflow_total_bbox_only_per_class": {str(k): int(v) for k, v in sorted(total_bbox_only_per_class.items())},
        "leakage": leakage,
        "kaggle": {
            "total_images": len(k_imgs),
            "total_masks": len(k_msks),
            "paired": len(paired),
            "missing_masks": len(missing_masks),
            "size_mismatches": len(size_mismatches),
            "non_strict_binary_masks": non_binary_count,
            "mean_white_pct": round(100.0 * float(np.mean(white_shares)), 2) if white_shares else 0.0,
            "min_white_pct": round(100.0 * float(np.min(white_shares)), 2) if white_shares else 0.0,
            "max_white_pct": round(100.0 * float(np.max(white_shares)), 2) if white_shares else 0.0,
            "sample_5_masks": sample5_info,
            "kaggle_10_files": [ip.name for ip, _ in k10],
        },
    }
    summary_path = OUT_DIR / "inspect_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  Saved {summary_path}")


if __name__ == "__main__":
    main()
