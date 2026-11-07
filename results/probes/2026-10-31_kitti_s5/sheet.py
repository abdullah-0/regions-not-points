"""Original and masked left picture at a few moments, with ORB-SLAM3-like ORB corners on the masked one."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

original, gated, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
moments = [float(x) for x in sys.argv[4:]]
stamps = [int(r[0]) for r in csv.reader(open(original / "mav0/cam0/data.csv")) if r and not r[0].startswith("#")]
orb = cv2.ORB_create(nfeatures=2000, scaleFactor=1.2, nlevels=8, fastThreshold=12)
rows = []
for at in moments:
    stamp = min(stamps, key=lambda s: abs((s - stamps[0]) / 1e9 - at))
    a = cv2.imread(str(original / f"mav0/cam0/data/{stamp}.png"))
    b = cv2.imread(str(gated / f"mav0/cam0/data/{stamp}.png"))
    grey = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    marked = b.copy()
    for k in orb.detect(grey, None):
        cv2.circle(marked, (int(k.pt[0]), int(k.pt[1])), 3, (0, 255, 0), 1)
    label = f"{(stamp - stamps[0]) / 1e9:.1f} s"
    cv2.putText(a, label + " original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(marked, label + " masked, ORB corners green", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    rows.append(np.vstack([a, marked]))
    cv2.imwrite(str(out / f"pair_{at:05.1f}s.jpg"), np.vstack([a, marked]), [cv2.IMWRITE_JPEG_QUALITY, 80])
print("written", [f"pair_{at:05.1f}s.jpg" for at in moments])
