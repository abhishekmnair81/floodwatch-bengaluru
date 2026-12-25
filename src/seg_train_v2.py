"""Train YOLOv8n-seg v2 on leak-free data/seg_pack2/.

Never modifies data/seg_pack, water_best.pt, or outputs/segmentation/runs/water_seg.
Writes:
  - outputs/segmentation/runs/water_v2/
  - models/segmentation/water_v2_best.pt
Checks epoch 1 wall-clock time; aborts if estimated 25-epoch total exceeds 120 min.
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import torch
from ultralytics import YOLO

DATA_YAML = Path("data/seg_pack2/data.yaml").resolve()
OUT_ROOT = Path("outputs/segmentation/runs").resolve()
RUN_NAME = "water_v2"
MODEL_OUT = Path("models/segmentation/water_v2_best.pt").resolve()
EPOCHS = 25
MAX_EST_MIN = 120.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-est-min", type=float, default=MAX_EST_MIN, help="Stop after epoch 1 if estimate exceeds this (0 disables)")
    args = parser.parse_args()

    epochs = args.epochs
    max_est_min = args.max_est_min

    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | Device: {device}", flush=True)
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    model = YOLO("yolov8n-seg.pt")
    epoch_start = {"t": time.perf_counter()}

    def on_epoch_start(trainer):
        epoch_start["t"] = time.perf_counter()

    def on_epoch_end(trainer):
        ep = trainer.epoch + 1
        ep_sec = time.perf_counter() - epoch_start["t"]
        est_min = (ep_sec * epochs) / 60.0
        print(f"[TIMING] Epoch {ep}/{epochs}: {ep_sec:.1f}s ({ep_sec/60:.2f} min) | est {epochs} epochs = {est_min:.1f} min", flush=True)
        if ep == 1 and max_est_min > 0 and est_min > max_est_min:
            print(f"[STOP] Estimated {est_min:.1f} min exceeds {max_est_min:.0f} min limit. Stopping for Colab.", flush=True)
            trainer.stop = True
            raise SystemExit(2)

    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_fit_epoch_end", on_epoch_end)

    t0 = time.perf_counter()
    model.train(
        data=str(DATA_YAML),
        imgsz=416,
        batch=8,
        epochs=epochs,
        patience=8,
        seed=42,
        workers=0,
        device=device,
        project=str(OUT_ROOT),
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    elapsed = time.perf_counter() - t0
    print(f"\n[DONE] water_v2 finished in {elapsed:.1f}s ({elapsed/60:.2f} min)", flush=True)

    best_pt = OUT_ROOT / RUN_NAME / "weights" / "best.pt"
    if best_pt.is_file():
        shutil.copy2(best_pt, MODEL_OUT)
        print(f"Saved best weights -> {MODEL_OUT}", flush=True)
    else:
        print(f"WARNING: best.pt not found at {best_pt}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
