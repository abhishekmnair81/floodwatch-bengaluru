"""Dataset cleanup agent for floodwatch-bengaluru.

Modes:
  --dry-run (default): Scan data/cleaned/train and data/cleaned/test, classify
      unwanted images without moving anything, save dry_run_report.csv and
      contact sheets (up to 30 thumbnails each) in outputs/cleanup_review/.
  --apply: Backup labels/severity.csv, move flagged files from the dry-run
      report into data/excluded/<reason>/<split>/ (never overwriting), prune
      missing rows from labels/severity.csv, and print before/after report.
"""

import argparse
import collections
import csv
import datetime
import math
import os
import shutil
import sys

import cv2
import imagehash
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "openai/clip-vit-base-patch32"
CLEAN_DIR = os.path.join("data", "cleaned")
EXCLUDED_DIR = os.path.join("data", "excluded")
LABELS_CSV = os.path.join("labels", "severity.csv")
REVIEW_DIR = os.path.join("outputs", "cleanup_review")
REPORT_CSV = os.path.join(REVIEW_DIR, "dry_run_report.csv")
SPLITS = ("train", "test")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

BATCH_SIZE = 16
BLUR_VAR_THRESH = 40.0
DARK_MEAN_THRESH = 25.0
MIN_DIM_THRESH = 160
PHASH_DIST_THRESH = 5

GOOD_PROMPTS = [
    "a flooded road with vehicles in water, seen from street level",
    "a waterlogged street with cars and bikes",
    "an underpass filled with water",
    "a road with shallow water or puddles after rain, street level view",
    "a wet street with thin rainwater covering parts of the road",
]

BAD_PROMPTS = {
    "talking_head": [
        "a person talking to the camera",
        "a news anchor in a studio",
        "a TV interview or reporter speaking into a microphone",
        "a close-up of a face",
    ],
    "aerial": [
        "an aerial drone view of a city from high above",
        "a bird's eye satellite view of buildings and city",
    ],
    "graphic": [
        "a map or a chart with text",
        "a news title card, logo, or full-screen text graphic",
        "a screenshot of text or social media post",
    ],
    "no_water": [
        "a completely dry road with no water and no puddles",
        "a dry sunny street with normal traffic and dry asphalt",
    ],
}

REASONS_ORDER = (
    "junk/blurry_or_dark",
    "junk/talking_head",
    "junk/aerial",
    "junk/graphic",
    "junk/no_water",
    "duplicates",
)


def get_video_id(filename: str) -> str:
    return filename.rsplit("_", 1)[0] if "_" in filename else filename


def list_images(split: str) -> list[str]:
    folder = os.path.join(CLEAN_DIR, split)
    if not os.path.isdir(folder):
        return []
    return sorted(
        f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTS)
    )


def check_blur_dark_small(img_path: str) -> tuple[bool, float, float, int, int]:
    """Return (is_bad, laplacian_var, mean_brightness, width, height)."""
    data = np.fromfile(img_path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return True, 0.0, 0.0, 0, 0
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean_bright = float(gray.mean())
    is_bad = (
        lap_var < BLUR_VAR_THRESH
        or mean_bright < DARK_MEAN_THRESH
        or min(w, h) < MIN_DIM_THRESH
    )
    return is_bad, lap_var, mean_bright, w, h


def find_duplicates_in_split(
    split: str, files: list[str], already_flagged: set[str]
) -> dict[str, str]:
    """Return mapping filename -> kept_match_filename for phash distance <= 5 within same video."""
    by_video: dict[str, list[tuple[str, imagehash.ImageHash]]] = collections.defaultdict(list)
    dups: dict[str, str] = {}

    for fname in files:
        if fname in already_flagged:
            continue
        path = os.path.join(CLEAN_DIR, split, fname)
        try:
            with Image.open(path) as im:
                h = imagehash.phash(im.convert("RGB"))
        except Exception:
            continue
        vid = get_video_id(fname)
        matched = None
        for kept_name, kept_h in by_video[vid]:
            if (h - kept_h) <= PHASH_DIST_THRESH:
                matched = kept_name
                break
        if matched is not None:
            dups[fname] = matched
        else:
            by_video[vid].append((fname, h))
    return dups


def classify_with_clip(
    split: str,
    files: list[str],
    model: CLIPModel,
    proc: CLIPProcessor,
    device: str,
) -> dict[str, dict]:
    """Run CLIP on files and return per-file decision/scores."""
    all_prompts = list(GOOD_PROMPTS)
    cat_slices: dict[str, slice] = {}
    idx = len(all_prompts)
    for cat, prompts in BAD_PROMPTS.items():
        cat_slices[cat] = slice(idx, idx + len(prompts))
        all_prompts.extend(prompts)

    n_good = len(GOOD_PROMPTS)
    results: dict[str, dict] = {}

    for i in range(0, len(files), BATCH_SIZE):
        batch_names = files[i : i + BATCH_SIZE]
        imgs = []
        valid_names = []
        for fname in batch_names:
            path = os.path.join(CLEAN_DIR, split, fname)
            try:
                imgs.append(Image.open(path).convert("RGB"))
                valid_names.append(fname)
            except Exception as exc:
                results[fname] = {
                    "action": "exclude",
                    "reason": "junk/blurry_or_dark",
                    "p_good": 0.0,
                    "p_bad": 1.0,
                    "top_cat": "unreadable",
                    "p_top_cat": 1.0,
                    "note": str(exc),
                }
        if not imgs:
            continue
        inputs = proc(
            text=all_prompts, images=imgs, return_tensors="pt", padding=True
        ).to(device)
        with torch.no_grad():
            probs = model(**inputs).logits_per_image.softmax(dim=1).cpu().numpy()

        for fname, p in zip(valid_names, probs):
            p_good = float(p[:n_good].sum())
            cat_scores = {cat: float(p[sl].sum()) for cat, sl in cat_slices.items()}
            top_cat = max(cat_scores, key=cat_scores.get)
            p_top = cat_scores[top_cat]
            p_bad = float(sum(cat_scores.values()))

            action = "keep"
            reason = ""
            note = ""

            if top_cat == "no_water":
                # Extra conservative because of puddles/thin water (Safe class) exception
                if p_top >= 0.55 and p_good < 0.30:
                    action = "exclude"
                    reason = "junk/no_water"
                elif p_top >= 0.30 and p_good < 0.55:
                    action = "keep"
                    reason = "uncertain"
                    note = "possible dry road vs shallow water"
            elif top_cat in ("talking_head", "aerial", "graphic"):
                if (p_top >= 0.45 and p_good < 0.35) or (p_bad >= 0.70 and p_top >= 0.35):
                    action = "exclude"
                    reason = f"junk/{top_cat}"
                elif p_bad >= 0.45 and p_good < 0.55:
                    action = "keep"
                    reason = "uncertain"
                    note = f"borderline {top_cat}"
            if action == "keep" and reason == "" and p_bad >= 0.50:
                action = "keep"
                reason = "uncertain"
                note = f"high combined bad prob ({p_bad:.2f})"

            results[fname] = {
                "action": action,
                "reason": reason,
                "p_good": p_good,
                "p_bad": p_bad,
                "top_cat": top_cat,
                "p_top_cat": p_top,
                "note": note,
            }
        print(
            f"  CLIP {split}: {min(i + BATCH_SIZE, len(files))}/{len(files)}",
            end="\r",
            flush=True,
        )
    print()
    return results


def make_contact_sheet(
    title: str,
    entries: list[tuple[str, str]],
    out_path: str,
    max_items: int = 30,
    cols: int = 5,
    thumb_w: int = 260,
    thumb_h: int = 160,
) -> None:
    """entries: list of (full_path, label_text)."""
    sample = entries[:max_items]
    if not sample:
        return
    rows = math.ceil(len(sample) / cols)
    pad = 10
    caption_h = 28
    header_h = 38
    canvas_w = cols * thumb_w + (cols + 1) * pad
    canvas_h = header_h + rows * (thumb_h + caption_h + pad) + pad
    sheet = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
        header_font = ImageFont.truetype("arial.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
        header_font = font

    draw.text(
        (pad, 8),
        f"{title} (showing {len(sample)} of {len(entries)})",
        fill=(255, 255, 255),
        font=header_font,
    )

    for idx, (path, label) in enumerate(sample):
        r = idx // cols
        c = idx % cols
        x = pad + c * (thumb_w + pad)
        y = header_h + pad + r * (thumb_h + caption_h + pad)
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((thumb_w, thumb_h))
                ox = x + (thumb_w - im.width) // 2
                oy = y + (thumb_h - im.height) // 2
                sheet.paste(im, (ox, oy))
        except Exception:
            draw.rectangle([x, y, x + thumb_w, y + thumb_h], fill=(80, 0, 0))
        draw.rectangle(
            [x, y, x + thumb_w, y + thumb_h], outline=(90, 90, 90), width=1
        )
        short_label = label if len(label) <= 36 else label[:33] + "..."
        draw.text((x + 2, y + thumb_h + 4), short_label, fill=(230, 230, 230), font=font)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    sheet.save(out_path, quality=88)


def run_dry_run() -> None:
    os.makedirs(REVIEW_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP model ({MODEL_NAME}) on {device}...")
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    proc = CLIPProcessor.from_pretrained(MODEL_NAME)

    all_rows = []
    for split in SPLITS:
        files = list_images(split)
        print(f"\nScanning {split}: {len(files)} images")

        blur_dark_flags: dict[str, tuple[float, float, int, int]] = {}
        remaining_for_clip: list[str] = []
        for fname in files:
            path = os.path.join(CLEAN_DIR, split, fname)
            is_bad, lap_var, mean_b, w, h = check_blur_dark_small(path)
            if is_bad:
                blur_dark_flags[fname] = (lap_var, mean_b, w, h)
                all_rows.append(
                    {
                        "split": split,
                        "file": fname,
                        "video_id": get_video_id(fname),
                        "action": "exclude",
                        "reason": "junk/blurry_or_dark",
                        "lap_var": f"{lap_var:.1f}",
                        "brightness": f"{mean_b:.1f}",
                        "size": f"{w}x{h}",
                        "p_good": "",
                        "p_bad": "",
                        "top_cat": "blurry_or_dark",
                        "p_top_cat": "",
                        "note": (
                            f"lap={lap_var:.1f} bright={mean_b:.1f} {w}x{h}"
                        ),
                    }
                )
            else:
                remaining_for_clip.append(fname)
        print(f"  blurry_or_dark flagged: {len(blur_dark_flags)}")

        clip_res = classify_with_clip(split, remaining_for_clip, model, proc, device)

        already_excluded = set(blur_dark_flags.keys())
        for fname, info in clip_res.items():
            if info["action"] == "exclude":
                already_excluded.add(fname)

        dups = find_duplicates_in_split(split, files, already_excluded)
        print(f"  duplicates flagged (within same video, phash <= {PHASH_DIST_THRESH}): {len(dups)}")

        for fname in remaining_for_clip:
            info = clip_res[fname]
            action = info["action"]
            reason = info["reason"]
            note = info["note"]
            if fname in dups:
                action = "exclude"
                reason = "duplicates"
                note = f"dup of {dups[fname]}"
            all_rows.append(
                {
                    "split": split,
                    "file": fname,
                    "video_id": get_video_id(fname),
                    "action": action,
                    "reason": reason,
                    "lap_var": "",
                    "brightness": "",
                    "size": "",
                    "p_good": f"{info['p_good']:.3f}",
                    "p_bad": f"{info['p_bad']:.3f}",
                    "top_cat": info["top_cat"],
                    "p_top_cat": f"{info['p_top_cat']:.3f}",
                    "note": note,
                }
            )

    fieldnames = [
        "split",
        "file",
        "video_id",
        "action",
        "reason",
        "lap_var",
        "brightness",
        "size",
        "p_good",
        "p_bad",
        "top_cat",
        "p_top_cat",
        "note",
    ]
    with open(REPORT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print("\n================ DRY RUN REPORT ================")
    total = len(all_rows)
    total_excl = sum(1 for r in all_rows if r["action"] == "exclude")
    total_unc = sum(1 for r in all_rows if r["reason"] == "uncertain")
    print(f"Total images scanned: {total}")
    print(f"Proposed to exclude : {total_excl}")
    print(f"Proposed to keep    : {total - total_excl} (of which uncertain: {total_unc})")

    print("\n--- Counts per reason ---")
    by_reason = collections.Counter(
        r["reason"] for r in all_rows if r["action"] == "exclude"
    )
    for reason in REASONS_ORDER:
        print(f"  {reason}: {by_reason.get(reason, 0)}")
    print(f"  uncertain (KEPT): {total_unc}")

    print("\n--- Counts per split ---")
    for split in SPLITS:
        s_rows = [r for r in all_rows if r["split"] == split]
        s_excl = [r for r in s_rows if r["action"] == "exclude"]
        s_unc = [r for r in s_rows if r["reason"] == "uncertain"]
        s_by_r = collections.Counter(r["reason"] for r in s_excl)
        print(
            f"  {split}: total={len(s_rows)}, exclude={len(s_excl)}, "
            f"keep={len(s_rows) - len(s_excl)}, uncertain={len(s_unc)}"
        )
        for reason in REASONS_ORDER:
            if s_by_r.get(reason, 0):
                print(f"    {reason}: {s_by_r[reason]}")

    print("\n--- Counts per video ID (before -> exclude -> after) ---")
    for split in SPLITS:
        print(f"  [{split}]")
        s_rows = [r for r in all_rows if r["split"] == split]
        vids = sorted({r["video_id"] for r in s_rows})
        for vid in vids:
            v_rows = [r for r in s_rows if r["video_id"] == vid]
            v_excl = sum(1 for r in v_rows if r["action"] == "exclude")
            v_after = len(v_rows) - v_excl
            warn = "  <-- LOW (<5)" if v_after < 5 else ""
            print(f"    {vid}: {len(v_rows)} -> -{v_excl} -> {v_after}{warn}")

    print("\n--- Example filenames per reason (up to 10) ---")
    for reason in (*REASONS_ORDER, "uncertain"):
        matching = [
            f"{r['split']}/{r['file']}"
            for r in all_rows
            if r["reason"] == reason
        ]
        print(f"  {reason} ({len(matching)}):")
        for ex in matching[:10]:
            print(f"    {ex}")

    print("\nGenerating review contact sheets in outputs/cleanup_review/ ...")
    sheet_reasons = (*REASONS_ORDER, "uncertain")
    for reason in sheet_reasons:
        matching_rows = [r for r in all_rows if r["reason"] == reason]
        if not matching_rows:
            continue
        entries = [
            (
                os.path.join(CLEAN_DIR, r["split"], r["file"]),
                f"{r['split']}/{r['file']}",
            )
            for r in matching_rows
        ]
        safe_name = reason.replace("/", "_")
        out_path = os.path.join(REVIEW_DIR, f"sheet_{safe_name}.jpg")
        make_contact_sheet(reason, entries, out_path, max_items=30)
        print(f"  Saved {out_path} ({min(30, len(entries))}/{len(entries)} shown)")

    print(f"\nDetailed CSV saved to: {REPORT_CSV}")
    print("NO files were moved. Waiting for approval before running --apply.")


def count_labels_csv(path: str) -> tuple[list[dict], collections.Counter]:
    counts: collections.Counter = collections.Counter()
    rows = []
    if not os.path.isfile(path):
        return rows, counts
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
            counts[(row["split"], row["label"])] += 1
    return rows, counts


def run_apply() -> None:
    if not os.path.isfile(REPORT_CSV):
        print(f"ERROR: Dry-run report not found at {REPORT_CSV}. Run --dry-run first.")
        sys.exit(1)

    # Before counts
    before_split_vid: dict[str, collections.Counter] = {}
    for split in SPLITS:
        files = list_images(split)
        before_split_vid[split] = collections.Counter(get_video_id(f) for f in files)
    before_label_rows, before_label_counts = count_labels_csv(LABELS_CSV)

    # Backup labels/severity.csv first
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join("labels", f"severity_backup_{ts}.csv")
    shutil.copy2(LABELS_CSV, backup_path)
    print(f"Backed up {LABELS_CSV} -> {backup_path}")

    # Move flagged files (never overwrite)
    moved = 0
    skipped_missing = 0
    skipped_exists = 0
    with open(REPORT_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["action"] != "exclude":
                continue
            src = os.path.join(CLEAN_DIR, row["split"], row["file"])
            dst_dir = os.path.join(EXCLUDED_DIR, row["reason"], row["split"])
            dst = os.path.join(dst_dir, row["file"])
            if not os.path.isfile(src):
                skipped_missing += 1
                continue
            if os.path.exists(dst):
                skipped_exists += 1
                print(f"SKIP (destination exists): {dst}")
                continue
            os.makedirs(dst_dir, exist_ok=True)
            shutil.move(src, dst)
            moved += 1

    print(
        f"Moved {moved} files to {EXCLUDED_DIR}/ "
        f"(skipped_missing={skipped_missing}, skipped_exists={skipped_exists})"
    )

    # Update labels/severity.csv
    kept_rows = []
    removed_rows = 0
    for row in before_label_rows:
        img_path = os.path.join(CLEAN_DIR, row["split"], row["file"])
        if os.path.isfile(img_path):
            kept_rows.append(row)
        else:
            removed_rows += 1

    with open(LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "file", "label"])
        writer.writeheader()
        for row in kept_rows:
            writer.writerow(
                {"split": row["split"], "file": row["file"], "label": row["label"]}
            )
    print(f"Updated {LABELS_CSV}: removed {removed_rows} rows, kept {len(kept_rows)} rows")

    # After counts
    after_split_vid: dict[str, collections.Counter] = {}
    for split in SPLITS:
        files = list_images(split)
        after_split_vid[split] = collections.Counter(get_video_id(f) for f in files)
    _, after_label_counts = count_labels_csv(LABELS_CSV)

    print("\n================ FINAL REPORT ================")
    print("--- Per split (before -> after) ---")
    for split in SPLITS:
        b = sum(before_split_vid[split].values())
        a = sum(after_split_vid[split].values())
        print(f"  {split}: {b} -> {a} (removed {b - a})")

    print("\n--- Per video ID (before -> after) ---")
    for split in SPLITS:
        print(f"  [{split}]")
        all_vids = sorted(set(before_split_vid[split]) | set(after_split_vid[split]))
        for vid in all_vids:
            b = before_split_vid[split].get(vid, 0)
            a = after_split_vid[split].get(vid, 0)
            print(f"    {vid}: {b} -> {a}")

    print("\n--- Per label class (before -> after) ---")
    all_keys = sorted(set(before_label_counts) | set(after_label_counts))
    for split, label in all_keys:
        b = before_label_counts.get((split, label), 0)
        a = after_label_counts.get((split, label), 0)
        print(f"  {split}, {label}: {b} -> {a}")

    print("\n--- Warnings ---")
    warnings = []
    for split in SPLITS:
        total_after = sum(after_split_vid[split].values())
        num_vids = sum(1 for v, c in after_split_vid[split].items() if c > 0)
        if split == "test" and total_after < 100:
            warnings.append(f"WARNING: test split has fewer than 100 images ({total_after})")
        if num_vids < 3:
            warnings.append(f"WARNING: {split} split has fewer than 3 videos ({num_vids})")
        for vid, c in sorted(after_split_vid[split].items()):
            if c < 5:
                warnings.append(f"WARNING: {split}/{vid} has fewer than 5 images ({c})")
    if warnings:
        for w in warnings:
            print(f"  {w}")
    else:
        print("  None")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean floodwatch-bengaluru dataset")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Report only (default)")
    group.add_argument("--apply", action="store_true", help="Move files and update CSV")
    args = parser.parse_args()
    if args.apply:
        run_apply()
    else:
        run_dry_run()


if __name__ == "__main__":
    main()
