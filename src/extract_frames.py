import cv2
import os
import glob

VIDEO_DIR = "data/raw/videos"
FRAME_DIR = "data/raw/frames"

# Videos reserved for testing (whole locations: KR Circle, Hebbal, Kodigehalli)
TEST_IDS = {
    "uSYdqMFmAwY", "P1tZCUBmPHI",   # KR Circle
    "ucZLixqRhH8", "i4r54x55CF0",   # Hebbal
    "22HSC2Z62cI",                  # Kodigehalli
}

# Videos to skip (talking only, not vehicles in water)
SKIP_IDS = {"y_SMWFXbcHM", "prSokqfkmVs"}

def interval_for(duration_sec):
    """Seconds between saved frames, based on video length."""
    if duration_sec <= 30:
        return 0.5      # short clips and Shorts
    if duration_sec <= 300:
        return 1.0      # medium videos
    return 3.0          # long news videos

for split in ("train", "test"):
    os.makedirs(os.path.join(FRAME_DIR, split), exist_ok=True)

total = 0
for path in sorted(glob.glob(os.path.join(VIDEO_DIR, "*.mp4"))):
    vid = os.path.splitext(os.path.basename(path))[0]
    if vid in SKIP_IDS:
        print(f"{vid}: skipped")
        continue

    split = "test" if vid in TEST_IDS else "train"
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    duration = frames / fps if fps else 0
    step = max(1, int(fps * interval_for(duration)))

    count, saved = 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if count % step == 0:
            out = os.path.join(FRAME_DIR, split, f"{vid}_{saved:04d}.jpg")
            cv2.imwrite(out, frame)
            saved += 1
        count += 1
    cap.release()

    total += saved
    print(f"{vid} [{split}] {duration:.0f}s -> {saved} frames")

print(f"\nTotal frames saved: {total}")