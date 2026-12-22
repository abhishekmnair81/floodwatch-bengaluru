import glob
import os

def count(pattern):
    return len(glob.glob(pattern, recursive=True))

print("=== BENGALURU FRAMES (your own data) ===")
print("raw train      :", count("data/raw/frames/train/*.jpg"))
print("raw test       :", count("data/raw/frames/test/*.jpg"))
print("cleaned train  :", count("data/cleaned/train/*.jpg"))
print("cleaned test   :", count("data/cleaned/test/*.jpg"))
print("rejected blur  :", count("data/rejected/blur/**/*.jpg"))
print("rejected dup   :", count("data/rejected/duplicate/**/*.jpg"))
print("rejected leak  :", count("data/rejected/leak/**/*.jpg"))

print("\n=== KAGGLE (water masks) ===")
print("images         :", count("data/raw/kaggle/flood_segmentation/Image/*"))
print("masks          :", count("data/raw/kaggle/flood_segmentation/Mask/*"))

print("\n=== ROBOFLOW ===")
base = "data/raw/roboflow/flood_seg_1"
if not os.path.exists(base):
    base = "data/raw/roboflow"
for s in ("train", "valid", "test"):
    print(f"{s:15}:", count(f"{base}/{s}/images/*"))
    