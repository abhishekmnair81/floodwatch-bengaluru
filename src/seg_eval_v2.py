"""Phase 3 pixel-level evaluation for water_v2_best.pt on leak-free data/seg_pack2/.

Never modifies data/seg_pack, water_best.pt, or v1 outputs.
Writes:
  - outputs/segmentation/bengaluru_overlays_v2/ (30 test + 15 train)
  - outputs/segmentation/run_summary_v2.json
"""

import csv
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

SEED = 42
SEG_PACK = Path("data/seg_pack2")
MODEL_PATH = Path("models/segmentation/water_v2_best.pt")
BENGALURU_TEST_DIR = Path("data/cleaned/test")
BENGALURU_TRAIN_DIR = Path("data/cleaned/train")
OVERLAY_DIR = Path("outputs/segmentation/bengaluru_overlays_v2")
OUT_SUMMARY = Path("outputs/segmentation/run_summary_v2.json")
RESULTS_CSV = Path("outputs/segmentation/runs/water_v2/results.csv")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CONF_THRESH = 0.25
IMGSZ = 416


def load_font(size: int = 13):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except Exception:
        return ImageFont.load_default()


def rasterize_gt_mask(lbl_path: Path, h: int, w: int) -> np.ndarray:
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
        if int(float(parts[0])) != 0:
            continue
        coords = [float(v) for v in parts[1:]]
        pts = np.array([[coords[i] * w, coords[i + 1] * h] for i in range(0, len(coords), 2)], dtype=np.float32)
        cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
    return mask.astype(bool)


def predict_union_mask(model: YOLO, img_path: Path, h: int, w: int, device: str) -> np.ndarray:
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
    for m in res.masks.data.cpu().numpy():
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        union |= (m > 0.5)
    return union


def score_records(records: list[dict], mode: str = "model") -> dict:
    ious_water, dices_water, ious_all, dices_all = [], [], [], []
    tp = fp = fn = tn = 0
    n_water = n_empty = 0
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
            s = 1.0 if pr_sum == 0 else 0.0
            ious_all.append(s)
            dices_all.append(s)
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


def run_overlays(model: YOLO, src_dir: Path, n: int, prefix: str, device: str, seed: int) -> list[dict]:
    imgs = sorted(p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    rng = random.Random(seed)
    sample = rng.sample(imgs, min(n, len(imgs)))
    tiles, stats = [], []
    for ip in sample:
        img_rgb = np.array(Image.open(ip).convert("RGB"))
        h, w = img_rgb.shape[:2]
        pr = predict_union_mask(model, ip, h, w, device)
        water_pct = 100.0 * float(pr.mean())
        vis = img_rgb.astype(np.float32)
        cyan = np.array([0.0, 210.0, 255.0], dtype=np.float32)
        vis[pr] = 0.55 * vis[pr] + 0.45 * cyan
        tiles.append((Image.fromarray(vis.astype(np.uint8)), f"{ip.name} | {water_pct:.1f}%"))
        stats.append({"file": ip.name, "predicted_water_pct": round(water_pct, 2)})

    for start in range(0, len(tiles), 15):
        chunk = tiles[start : start + 15]
        out_p = OVERLAY_DIR / f"{prefix}_{start + 1}_{start + len(chunk)}.jpg"
        make_overlay_sheet(f"{prefix} {start + 1}-{start + len(chunk)} (cyan=pred water, conf>=0.25)", chunk, out_p, cols=5)
        print(f"  Saved {out_p}")
    return stats


def main() -> None:
    import torch
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Loading {MODEL_PATH} on device={device} (conf>={CONF_THRESH}, imgsz={IMGSZ})")
    model = YOLO(str(MODEL_PATH))

    eval_summary = {}
    for split in ("valid", "test"):
        img_dir = SEG_PACK / split / "images"
        lbl_dir = SEG_PACK / split / "labels"
        imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        t0 = time.perf_counter()
        records = []
        for ip in imgs:
            with Image.open(ip) as im:
                w, h = im.size
            gt = rasterize_gt_mask(lbl_dir / f"{ip.stem}.txt", h, w)
            pr = predict_union_mask(model, ip, h, w, device)
            records.append({"file": ip.name, "gt": gt, "pr": pr})
        elapsed = time.perf_counter() - t0

        res_m = score_records(records, "model")
        res_0 = score_records(records, "all_zero")
        res_1 = score_records(records, "all_one")
        eval_summary[split] = {
            "eval_time_sec": round(elapsed, 2),
            "model": res_m,
            "baseline_no_water": res_0,
            "baseline_water_everywhere": res_1,
        }
        print(f"\n================ {split.upper()} ({elapsed:.1f}s) ================")
        print(f"  n={res_m['n_images']} (water={res_m['n_water']}, empty={res_m['n_empty']})")
        print(f"  {'Set':<26} {'IoU(w)':>7} {'Dice(w)':>8} {'IoU(all)':>9} {'Prec':>7} {'Rec':>7}")
        for lbl, d in [("model [v2]", res_m), ("no water baseline", res_0), ("water everywhere", res_1)]:
            print(f"  {lbl:<26} {d['mean_iou_water']:>7.4f} {d['mean_dice_water']:>8.4f} {d['mean_iou_all']:>9.4f} {d['pixel_precision']:>7.4f} {d['pixel_recall']:>7.4f}")

    print("\n=== BENGALURU v2 OVERLAYS (30 test + 15 train, no GT masks) ===")
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    test_stats = run_overlays(model, BENGALURU_TEST_DIR, 30, "bengaluru_test_v2", device, SEED)
    train_stats = run_overlays(model, BENGALURU_TRAIN_DIR, 15, "bengaluru_train_v2", device, SEED)

    training_info = {}
    if RESULTS_CSV.is_file():
        with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
            rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
        if rows:
            best_row = max(rows, key=lambda r: float(r.get("metrics/mAP50-95(M)", 0.0)))
            training_info = {
                "epochs_completed": len(rows),
                "best_epoch": int(float(best_row.get("epoch", 0))),
                "best_val_mask_mAP50": float(best_row.get("metrics/mAP50(M)", 0.0)),
                "best_val_mask_mAP50_95": float(best_row.get("metrics/mAP50-95(M)", 0.0)),
                "best_val_box_mAP50_95": float(best_row.get("metrics/mAP50-95(B)", 0.0)),
                "final_time_sec": float(rows[-1].get("time", 0.0)),
            }

    summary = {
        "model_path": str(MODEL_PATH),
        "pack_path": str(SEG_PACK),
        "device_eval": device,
        "conf_thresh": CONF_THRESH,
        "imgsz": IMGSZ,
        "training": training_info,
        "evaluation": eval_summary,
        "bengaluru_test_30": test_stats,
        "bengaluru_train_15": train_stats,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_SUMMARY}")


if __name__ == "__main__":
    main()
