"""Phase 3 pixel-level evaluation for floodwatch-bengaluru water segmentation.

- Evaluates models/segmentation/water_best.pt ONCE on VALID and TEST splits.
- Reads outputs/segmentation/leaky_files.txt AND also checks imagehash.phash
  near-duplicates vs train (dist <= 5) so CLEAN excludes BOTH sets.
- Reports (a) ALL images and (b) CLEAN images side by side, plus the two
  trivial baselines ("predict no water" and "predict water everywhere").
- Saves overlay contact sheets for 30 random Bengaluru frames from
  data/cleaned/test in outputs/segmentation/bengaluru_overlays/.
- Writes outputs/segmentation/run_summary.json.

Does NOT modify or delete any existing file in data/raw/, data/cleaned/, labels/, or src/.
"""

import csv
import json
import math
import random
import time
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

SEED = 42
SEG_PACK = Path("data/seg_pack")
MODEL_PATH = Path("models/segmentation/water_best.pt")
LEAKY_FILE = Path("outputs/segmentation/leaky_files.txt")
BENGALURU_TEST_DIR = Path("data/cleaned/test")
OVERLAY_DIR = Path("outputs/segmentation/bengaluru_overlays")
OUT_SUMMARY = Path("outputs/segmentation/run_summary.json")
RESULTS_CSV = Path("outputs/segmentation/runs/water_seg/results.csv")
PREPARE_JSON = Path("data/seg_pack/prepare_summary.json")
INSPECT_JSON = Path("outputs/segmentation/inspect/inspect_summary.json")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CONF_THRESH = 0.25
IMGSZ = 416
PHASH_THRESH = 5


def load_font(size: int = 14):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def rasterize_gt_mask(lbl_path: Path, h: int, w: int) -> np.ndarray:
    """Return boolean mask (H, W) as union of all class-0 water polygons."""
    mask = np.zeros((h, w), dtype=np.uint8)
    if not lbl_path.is_file():
        return mask.astype(bool)
    raw = lbl_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not raw:
        return mask.astype(bool)
    for line in raw.splitlines():
        parts = line.strip().split()
        if len(parts) < 7 or (len(parts) - 1) % 2 != 0:
            continue
        cls_id = int(float(parts[0]))
        if cls_id != 0:
            continue
        coords = [float(v) for v in parts[1:]]
        pts = np.array(
            [[coords[i] * w, coords[i + 1] * h] for i in range(0, len(coords), 2)],
            dtype=np.float32,
        )
        pts_int = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts_int], 1)
    return mask.astype(bool)


def predict_union_mask(model: YOLO, img_path: Path, h: int, w: int, device: str) -> np.ndarray:
    """Return boolean mask (H, W) as union of predicted water instances (conf >= 0.25)."""
    res = model.predict(
        source=str(img_path),
        imgsz=IMGSZ,
        conf=CONF_THRESH,
        device=device,
        verbose=False,
        retina_masks=True,
    )[0]
    union = np.zeros((h, w), dtype=bool)
    if res.masks is None or res.masks.data is None or len(res.masks.data) == 0:
        return union
    mdata = res.masks.data.cpu().numpy()
    for m in mdata:
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        union |= (m > 0.5)
    return union


def score_records(records: list[dict], mode: str = "model") -> dict:
    """mode: 'model' | 'all_zero' | 'all_one'."""
    ious_water = []
    dices_water = []
    ious_all = []
    dices_all = []
    tp = fp = fn = tn = 0
    n_water = 0
    n_empty = 0

    for rec in records:
        gt = rec["gt"]
        if mode == "model":
            pr = rec["pr"]
        elif mode == "all_zero":
            pr = np.zeros_like(gt, dtype=bool)
        elif mode == "all_one":
            pr = np.ones_like(gt, dtype=bool)
        else:
            raise ValueError(mode)

        inter = int(np.count_nonzero(gt & pr))
        gt_sum = int(np.count_nonzero(gt))
        pr_sum = int(np.count_nonzero(pr))
        union = gt_sum + pr_sum - inter
        tp += inter
        fp += (pr_sum - inter)
        fn += (gt_sum - inter)
        tn += int(gt.size - union)

        if gt_sum > 0:
            n_water += 1
            iou = inter / union if union > 0 else 0.0
            dice = (2.0 * inter) / (gt_sum + pr_sum) if (gt_sum + pr_sum) > 0 else 0.0
            ious_water.append(iou)
            dices_water.append(dice)
            ious_all.append(iou)
            dices_all.append(dice)
        else:
            n_empty += 1
            # Empty GT: empty pred -> 1.0, any false water -> 0.0
            score = 1.0 if pr_sum == 0 else 0.0
            ious_all.append(score)
            dices_all.append(score)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "n_images": len(records),
        "n_water": n_water,
        "n_empty": n_empty,
        "mean_iou_water": round(float(np.mean(ious_water)), 4) if ious_water else 0.0,
        "mean_dice_water": round(float(np.mean(dices_water)), 4) if dices_water else 0.0,
        "mean_iou_all": round(float(np.mean(ious_all)), 4) if ious_all else 0.0,
        "mean_dice_all": round(float(np.mean(dices_all)), 4) if dices_all else 0.0,
        "pixel_precision": round(float(prec), 4),
        "pixel_recall": round(float(rec_val), 4),
    }


def make_overlay_sheet(title: str, tiles: list[tuple[Image.Image, str]], out_path: Path, cols: int = 5, tw: int = 300, th: int = 200) -> None:
    rows = math.ceil(len(tiles) / cols)
    pad, cap_h, hdr_h = 10, 30, 38
    cw = cols * tw + (cols + 1) * pad
    ch = hdr_h + rows * (th + cap_h + pad) + pad
    canvas = Image.new("RGB", (cw, ch), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    font = load_font(12)
    hfont = load_font(18)
    draw.text((pad, 8), title, fill=(255, 255, 255), font=hfont)
    for idx, (im, label) in enumerate(tiles):
        r, c = idx // cols, idx % cols
        x = pad + c * (tw + pad)
        y = hdr_h + pad + r * (th + cap_h + pad)
        cp = im.copy()
        cp.thumbnail((tw, th))
        canvas.paste(cp, (x + (tw - cp.width) // 2, y + (th - cp.height) // 2))
        draw.rectangle([x, y, x + tw, y + th], outline=(90, 90, 90), width=1)
        draw.text((x + 2, y + th + 5), label[:42], fill=(230, 230, 230), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def main() -> None:
    import torch
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Loading model: {MODEL_PATH} on device={device} (conf>={CONF_THRESH}, imgsz={IMGSZ})")
    model = YOLO(str(MODEL_PATH))

    # Load leaky_files.txt (do NOT modify)
    leaky_set: dict[str, set[str]] = {"valid": set(), "test": set()}
    if LEAKY_FILE.is_file():
        for line in LEAKY_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip().replace("\\", "/")
            if not line or "/" not in line:
                continue
            sp, fname = line.split("/", 1)
            if sp in leaky_set:
                leaky_set[sp].add(fname)
    print(f"Loaded leaky_files.txt: valid={len(leaky_set['valid'])}, test={len(leaky_set['test'])}")

    # Compute phash of seg_pack/train for extra near-duplicate check
    train_imgs = sorted(p for p in (SEG_PACK / "train" / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)
    train_arr = np.array(
        [imagehash.phash(Image.open(p).convert("RGB")).hash.flatten() for p in train_imgs],
        dtype=np.uint8,
    )
    print(f"Hashed {len(train_imgs)} train images for phash <= {PHASH_THRESH} check.")

    eval_summary = {}
    for split in ("valid", "test"):
        img_dir = SEG_PACK / split / "images"
        lbl_dir = SEG_PACK / split / "labels"
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

        records = []
        n_in_leaky_file = 0
        n_extra_phash = 0
        n_total_phash = 0
        t0 = time.perf_counter()

        for ip in imgs:
            with Image.open(ip) as im:
                rgb = im.convert("RGB")
                w, h = rgb.size
                hv = imagehash.phash(rgb).hash.flatten().astype(np.uint8)
            min_d = int(np.count_nonzero(train_arr != hv, axis=1).min())
            is_phash_dup = min_d <= PHASH_THRESH
            is_leaky_list = ip.name in leaky_set[split]
            if is_leaky_list:
                n_in_leaky_file += 1
            if is_phash_dup:
                n_total_phash += 1
            if is_phash_dup and not is_leaky_list:
                n_extra_phash += 1

            gt = rasterize_gt_mask(lbl_dir / f"{ip.stem}.txt", h, w)
            pr = predict_union_mask(model, ip, h, w, device)
            records.append({
                "file": ip.name,
                "gt": gt,
                "pr": pr,
                "is_leaky": is_leaky_list or is_phash_dup,
            })

        elapsed = time.perf_counter() - t0
        clean_records = [r for r in records if not r["is_leaky"]]
        n_excl = len(records) - len(clean_records)

        res_all = score_records(records, "model")
        res_all_zero = score_records(records, "all_zero")
        res_all_one = score_records(records, "all_one")

        res_clean = score_records(clean_records, "model")
        res_clean_zero = score_records(clean_records, "all_zero")
        res_clean_one = score_records(clean_records, "all_one")

        eval_summary[split] = {
            "eval_time_sec": round(elapsed, 2),
            "counts": {
                "total_in_seg_pack": len(records),
                "excluded_from_leaky_files_txt": n_in_leaky_file,
                "phash_le5_matches_in_seg_pack": n_total_phash,
                "additional_excluded_by_phash_only": n_extra_phash,
                "total_excluded": n_excl,
                "clean_remaining": len(clean_records),
            },
            "all": {
                "model": res_all,
                "baseline_no_water": res_all_zero,
                "baseline_water_everywhere": res_all_one,
            },
            "clean": {
                "model": res_clean,
                "baseline_no_water": res_clean_zero,
                "baseline_water_everywhere": res_clean_one,
            },
        }

        print(f"\n================ {split.upper()} ({elapsed:.1f}s) ================")
        print(
            f"  total={len(records)} | in leaky_files.txt={n_in_leaky_file} | "
            f"phash<=5={n_total_phash} (extra beyond leaky_files={n_extra_phash}) | "
            f"excluded={n_excl} | CLEAN={len(clean_records)}"
        )
        print(f"  {'Set':<28} {'n':>4} {'IoU(w)':>7} {'Dice(w)':>8} {'IoU(all)':>9} {'Prec':>7} {'Rec':>7}")
        for label, d in [
            ("ALL - model", res_all),
            ("ALL - no water", res_all_zero),
            ("ALL - water everywhere", res_all_one),
            ("CLEAN - model [HEADLINE]", res_clean),
            ("CLEAN - no water", res_clean_zero),
            ("CLEAN - water everywhere", res_clean_one),
        ]:
            print(
                f"  {label:<28} {d['n_images']:>4} {d['mean_iou_water']:>7.4f} "
                f"{d['mean_dice_water']:>8.4f} {d['mean_iou_all']:>9.4f} "
                f"{d['pixel_precision']:>7.4f} {d['pixel_recall']:>7.4f}"
            )

    # Bengaluru visual check: 30 random frames from data/cleaned/test
    print("\n=== BENGALURU VISUAL CHECK (30 random frames, no GT masks) ===")
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    b_imgs = sorted(p for p in BENGALURU_TEST_DIR.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    rng = random.Random(SEED)
    b_sample = rng.sample(b_imgs, min(30, len(b_imgs)))
    b_tiles = []
    b_stats = []
    for ip in b_sample:
        img_rgb = np.array(Image.open(ip).convert("RGB"))
        h, w = img_rgb.shape[:2]
        pr = predict_union_mask(model, ip, h, w, device)
        water_pct = 100.0 * float(pr.mean())
        vis = img_rgb.astype(np.float32)
        cyan = np.array([0.0, 210.0, 255.0], dtype=np.float32)
        vis[pr] = 0.55 * vis[pr] + 0.45 * cyan
        b_tiles.append((Image.fromarray(vis.astype(np.uint8)), f"{ip.name} | {water_pct:.1f}%"))
        b_stats.append({"file": ip.name, "predicted_water_pct": round(water_pct, 2)})

    s1 = OVERLAY_DIR / "bengaluru_overlays_1_15.jpg"
    s2 = OVERLAY_DIR / "bengaluru_overlays_16_30.jpg"
    make_overlay_sheet("Bengaluru data/cleaned/test Overlays 1-15 (cyan = pred water, conf>=0.25)", b_tiles[:15], s1, cols=5)
    make_overlay_sheet("Bengaluru data/cleaned/test Overlays 16-30 (cyan = pred water, conf>=0.25)", b_tiles[15:], s2, cols=5)
    print(f"  Saved {s1}")
    print(f"  Saved {s2}")

    # Read training metadata from results.csv if available
    training_info = {}
    if RESULTS_CSV.is_file():
        with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            # ultralytics chooses best epoch by mask mAP50-95
            rows_clean = [{k.strip(): v.strip() for k, v in r.items()} for r in rows]
            map_key = "metrics/mAP50-95(M)"
            best_row = max(rows_clean, key=lambda r: float(r.get(map_key, 0.0)))
            training_info = {
                "epochs_completed": len(rows_clean),
                "best_epoch": int(float(best_row.get("epoch", 0))),
                "best_val_mask_mAP50": float(best_row.get("metrics/mAP50(M)", 0.0)),
                "best_val_mask_mAP50_95": float(best_row.get(map_key, 0.0)),
                "best_val_box_mAP50_95": float(best_row.get("metrics/mAP50-95(B)", 0.0)),
                "final_time_sec": float(rows_clean[-1].get("time", 0.0)),
            }

    prepare_info = json.loads(PREPARE_JSON.read_text(encoding="utf-8")) if PREPARE_JSON.is_file() else {}
    inspect_info = json.loads(INSPECT_JSON.read_text(encoding="utf-8")) if INSPECT_JSON.is_file() else {}

    summary = {
        "model_path": str(MODEL_PATH),
        "device_eval": device,
        "conf_thresh": CONF_THRESH,
        "imgsz": IMGSZ,
        "training": training_info,
        "prepare_counts": prepare_info.get("splits", {}),
        "phase1_phash_leakage": inspect_info.get("leakage", {}),
        "evaluation": eval_summary,
        "bengaluru_30_samples": b_stats,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
