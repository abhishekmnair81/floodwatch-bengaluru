import glob
import os
from collections import Counter

c = Counter(os.path.basename(p).rsplit("_", 1)[0] for p in glob.glob("data/cleaned/test/*.jpg"))
total = sum(c.values())
for vid, n in c.most_common():
    print(f"{vid:14} {n:4}  {100 * n / total:4.0f}%")