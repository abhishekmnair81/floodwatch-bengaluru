"""Confidence sweep (valid only), empty-image visual check, and one-shot test score for water_v2_best.pt.

Modes:
  --mode sweep
      1) Generates 2 contact sheets (24 images each, 4 cols) of random EMPTY test
         images with predicted water masks at conf=0.25 in outputs/segmentation/empty_check/.
         No test metrics are computed or printed.
      2) Sweeps conf = 0.25, 0.35, 0.45, 0.55, 0.65 on the VALID split ONLY.
         Saves valid_sweep.json.
  --mode test --chosen-conf <val>
      Scores the TEST split ONCE at conf=0.25 and conf=<val> side by side.
      Saves test_compare.json.

Never modifies any dataset file.
"""

import argparse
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
EMPTY_OUT = Path("outputs/segmentation/empty_check")
SWEEP_JSON = EMPTY_OUT / "valid_sweep.json"
TEST_JSON = EMPTY_OUT / "test_compare.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
IMGSZ = 416
CONFS = [0.25, 0.35, 0.45, 0.55, 0.65]


def load_font(size: int = 12):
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


def predict_instances(model: YOLO, img_path: Path, h: int, w: int, device: str, min_conf: float = 0.25):
    """Run inference ONCE at min_conf and return list of (conf, bool_mask)."""
    res = model.predict(
        source=str(img_path),
        imgsz=IMGSZ,
        conf=min_conf,
        device=device,
        verbose=False,
        retina_masks=True,
    )[0]
    if res.masks is None or res.masks.data is None or res.boxes is None or len(res.masks.data) == 0:
        return []
    confs = res.boxes.conf.cpu().numpy().tolist()
    mdata = res.masks.data.cpu().numpy()
    out = []
    for c, m in zip(confs, mdata):
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        out.append((float(c), m > 0.5))
    return out


def union_at_conf(instances: list[tuple[float, np.ndarray]], h: int, w: int, thresh: float) -> np.ndarray:
    u = np.zeros((h, w), dtype=bool)
    for c, m in instances:
        if c >= thresh:
            u |= m
    return u


def score_at_conf(cache: list[dict], thresh: float) -> dict:
    ious_w, dices_w, ious_all = [], [], []
    tp = fp = fn = 0
    n_water = 0
    n_empty = 0
    n_empty_clean = 0

    for item in cache:
        gt = item["gt"]
        h, w = gt.shape
        pr = union_at_conf(item["inst"], h, w, thresh)
        inter = int(np.count_nonzero(gt & pr))
        gt_sum = int(np.count_nonzero(gt))
        pr_sum = int(np.count_nonzero(pr))
        union = gt_sum + pr_sum - inter
        tp += inter
        fp += (pr_sum - inter)
        fn += (gt_sum - inter)
        if gt_sum > 0:
            n_water += 1
            iou = inter / union if union > 0 else 0.0
            dice = (2.0 * inter) / (gt_sum + pr_sum) if (gt_sum + pr_sum) > 0 else 0.0
            ious_w.append(iou)
            dices_w.append(dice)
            ious_all.append(iou)
        else:
            n_empty += 1
            is_clean = (pr_sum == 0)
            if is_clean:
                n_empty_clean += 1
            ious_all.append(1.0 if is_clean else 0.0)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "conf": thresh,
        "n_images": len(cache),
        "n_water": n_water,
        "n_empty": n_empty,
        "mean_iou_water": round(float(np.mean(ious_w)), 4) if ious_w else 0.0,
        "mean_dice_water": round(float(np.mean(dices_w)), 4) if dices_w else 0.0,
        "mean_iou_all": round(float(np.mean(ious_all)), 4) if ious_all else 0.0,
        "pixel_precision": round(float(prec), 4),
        "pixel_recall": round(float(rec), 4),
        "empty_no_water_count": n_empty_clean,
        "empty_no_water_pct": round(100.0 * n_empty_clean / max(n_empty, 1), 2),
    }


def make_sheet(title: str, tiles: list[tuple[Image.Image, str]], out_path: Path, cols: int = 4, tw: int = 330, th: int = 215) -> None:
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
        draw.text((x + 2, y + th + 5), label[:44], fill=(230, 230, 230), font=font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=90)


def run_sweep() -> None:
    import torch
    device = "0" if torch.cuda.is_available() else "cpu"
    EMPTY_OUT.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL_PATH))

    # 1. Empty-label TEST contact sheets (visual inspection only, NO metrics)
    test_img_dir = SEG_PACK / "test" / "images"
    test_lbl_dir = SEG_PACK / "test" / "labels"
    empty_test = []
    for ip in sorted(p for p in test_img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
        lp = test_lbl_dir / f"{ip.stem}.txt"
        raw = lp.read_text(encoding="utf-8", errors="ignore").strip() if lp.is_file() else ""
        if not raw:
            empty_test.append(ip)
    print(f"Found {len(empty_test)} empty-label images in data/seg_pack2/test.")
    rng = random.Random(SEED)
    chosen_empty = rng.sample(empty_test, min(48, len(empty_test)))

    tiles = []
    empty_sheet_meta = []
    for ip in chosen_empty:
        rgb = np.array(Image.open(ip).convert("RGB"))
        h, w = rgb.shape[:2]
        inst = predict_instances(model, ip, h, w, device, min_conf=0.25)
        pr = union_at_conf(inst, h, w, 0.25)
        pct = 100.0 * float(pr.mean())
        max_c = max((c for c, _ in inst), default=0.0)
        vis = rgb.astype(np.float32)
        vis[pr] = 0.55 * vis[pr] + 0.45 * np.array([0.0, 210.0, 255.0], dtype=np.float32)
        short = ip.name.split(".rf.")[0][:22]
        tiles.append((Image.fromarray(vis.astype(np.uint8)), f"{short} | {pct:.1f}% (c={max_c:.2f})"))
        empty_sheet_meta.append({"file": ip.name, "pred_water_pct_at_025": round(pct, 2), "max_conf": round(max_c, 3)})

    s1 = EMPTY_OUT / "empty_test_sheet_1_24.jpg"
    s2 = EMPTY_OUT / "empty_test_sheet_25_48.jpg"
    make_sheet("TEST empty-label images 1-24 (cyan=pred water at conf>=0.25)", tiles[:24], s1, cols=4)
    make_sheet("TEST empty-label images 25-48 (cyan=pred water at conf>=0.25)", tiles[24:48], s2, cols=4)
    print(f"Saved {s1} ({len(tiles[:24])} images)")
    print(f"Saved {s2} ({len(tiles[24:48])} images)")

    # 2. Confidence sweep on VALID split ONLY
    val_img_dir = SEG_PACK / "valid" / "images"
    val_lbl_dir = SEG_PACK / "valid" / "labels"
    val_imgs = sorted(p for p in val_img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    print(f"\nRunning inference ONCE on VALID ({len(val_imgs)} images) at min_conf=0.25...")
    t0 = time.perf_counter()
    cache = []
    for ip in val_imgs:
        with Image.open(ip) as im:
            w, h = im.size
        gt = rasterize_gt_mask(val_lbl_dir / f"{ip.stem}.txt", h, w)
        inst = predict_instances(model, ip, h, w, device, min_conf=0.25)
        cache.append({"gt": gt, "inst": inst})
    elapsed = time.perf_counter() - t0
    print(f"Valid inference done in {elapsed:.1f}s\n")

    print("=== VALIDATION CONFIDENCE SWEEP (VALID SPLIT ONLY) ===")
    print(f"{'conf':>6} {'IoU(w)':>7} {'Dice(w)':>8} {'IoU(all)':>9} {'Prec':>7} {'Rec':>7} {'Empty=0':>16}")
    rows = []
    for c in CONFS:
        r = score_at_conf(cache, c)
        rows.append(r)
        print(
            f"{r['conf']:>6.2f} {r['mean_iou_water']:>7.4f} {r['mean_dice_water']:>8.4f} "
            f"{r['mean_iou_all']:>9.4f} {r['pixel_precision']:>7.4f} {r['pixel_recall']:>7.4f} "
            f"{r['empty_no_water_count']:>3d}/{r['n_empty']:<3d} ({r['empty_no_water_pct']:5.1f}%)"
        )

    SWEEP_JSON.write_text(json.dumps({"valid_sweep": rows, "empty_test_48_files": empty_sheet_meta}, indent=2), encoding="utf-8")
    print(f"\nSaved {SWEEP_JSON}")


def run_test_once(chosen_conf: float) -> None:
    import torch
    device = "0" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(MODEL_PATH))
    test_img_dir = SEG_PACK / "test" / "images"
    test_lbl_dir = SEG_PACK / "test" / "labels"
    test_imgs = sorted(p for p in test_img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    print(f"Scoring TEST ONCE ({len(test_imgs)} images) at conf=0.25 and chosen conf={chosen_conf:.2f}...")
    t0 = time.perf_counter()
    cache = []
    for ip in test_imgs:
        with Image.open(ip) as im:
            w, h = im.size
        gt = rasterize_gt_mask(test_lbl_dir / f"{ip.stem}.txt", h, w)
        inst = predict_instances(model, ip, h, w, device, min_conf=min(0.25, chosen_conf))
        cache.append({"gt": gt, "inst": inst})
    elapsed = time.perf_counter() - t0

    r_base = score_at_conf(cache, 0.25)
    r_chosen = score_at_conf(cache, chosen_conf)

    print(f"\n=== TEST COMPARISON ({elapsed:.1f}s) ===")
    print(f"{'conf':>6} {'IoU(w)':>7} {'Dice(w)':>8} {'IoU(all)':>9} {'Prec':>7} {'Rec':>7} {'Empty=0':>16}")
    for r in (r_base, r_chosen):
        print(
            f"{r['conf']:>6.2f} {r['mean_iou_water']:>7.4f} {r['mean_dice_water']:>8.4f} "
            f"{r['mean_iou_all']:>9.4f} {r['pixel_precision']:>7.4f} {r['pixel_recall']:>7.4f} "
            f"{r['empty_no_water_count']:>3d}/{r['n_empty']:<3d} ({r['empty_no_water_pct']:5.1f}%)"
        )
    TEST_JSON.write_text(json.dumps({"chosen_conf_from_valid": chosen_conf, "test_at_025": r_base, "test_at_chosen": r_chosen}, indent=2), encoding="utf-8")
    print(f"Saved {TEST_JSON}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["sweep", "test"], required=True)
    p.add_argument("--chosen-conf", type=float, default=0.25)
    args = p.parse_args()
    if args.mode == "sweep":
        run_sweep()
    else:
        run_test_once(args.chosen_conf)


if __name__ == "__main__":
    main()
