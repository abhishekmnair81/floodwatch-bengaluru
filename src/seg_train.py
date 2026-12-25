"""Train YOLOv8n-seg water segmentation model on data/seg_pack/.

Supports:
  --epochs 1 --run-name probe_1ep   (speed probe before committing to full run)
  --epochs 30 --run-name water_seg  (full run; saves best weights to models/segmentation/water_best.pt)
"""

import argparse
import shutil
import time
from pathlib import Path

import torch
from ultralytics import YOLO

DATA_YAML = Path("data/seg_pack/data.yaml").resolve()
OUT_ROOT = Path("outputs/segmentation").resolve()
MODEL_OUT = Path("models/segmentation/water_best.pt").resolve()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", type=str, default="water_seg")
    parser.add_argument("--save-best", action="store_true")
    args = parser.parse_args()

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()} | Using device: {device}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolov8n-seg.pt")
    t0 = time.perf_counter()
    results = model.train(
        data=str(DATA_YAML),
        imgsz=args.imgsz,
        batch=args.batch,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
        workers=0,
        device=device,
        project=str(OUT_ROOT / "runs"),
        name=args.run_name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    elapsed = time.perf_counter() - t0
    per_epoch = elapsed / max(args.epochs, 1)
    est_30_min = (per_epoch * 30.0) / 60.0
    print(
        f"\n[DONE] run={args.run_name} | epochs={args.epochs} | "
        f"elapsed={elapsed:.1f}s ({elapsed/60:.2f} min) | "
        f"avg/epoch={per_epoch:.1f}s | est_30_epochs={est_30_min:.1f} min",
        flush=True,
    )

    run_dir = OUT_ROOT / "runs" / args.run_name
    best_pt = run_dir / "weights" / "best.pt"
    if args.save_best and best_pt.is_file():
        shutil.copy2(best_pt, MODEL_OUT)
        print(f"Copied best weights: {best_pt} -> {MODEL_OUT}", flush=True)


if __name__ == "__main__":
    main()
