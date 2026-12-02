"""Cut a bottle-centred square window out of the rippled recording as grayscale PNG frames.

usage: python extract_window.py <out_dir> [start=240] [count=200]
Crop: 1400x1400 px at x=712, y=620 of the 3840x2160 frame, resized to 512x512 (area interpolation); the pipeline
loader then takes this square as is and resizes to 256x256. Grayscale conversion matches the video path of the loader.
"""
import sys
from pathlib import Path

import cv2

out = Path(sys.argv[1])
start = int(sys.argv[2]) if len(sys.argv) > 2 else 240
count = int(sys.argv[3]) if len(sys.argv) > 3 else 200
X0, Y0, SIDE = 712, 620, 1400
out.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture("vids/20261202_152111_2.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, start)
for i in range(count):
    ok, f = cap.read()
    if not ok:
        raise SystemExit(f"decode stopped at {i}")
    if i == 0:  # colour frame + colour crop for the report figure
        cv2.imwrite(str(out.parent / f"{out.name}_frame0_full.png"), cv2.resize(f, (1280, 720), interpolation=cv2.INTER_AREA))
        cv2.imwrite(str(out.parent / f"{out.name}_frame0_crop.png"), cv2.resize(f[Y0:Y0 + SIDE, X0:X0 + SIDE], (512, 512), interpolation=cv2.INTER_AREA))
    g = cv2.cvtColor(f[Y0:Y0 + SIDE, X0:X0 + SIDE], cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(out / f"{i:04d}.png"), cv2.resize(g, (512, 512), interpolation=cv2.INTER_AREA))
print("wrote", count, "frames from", start, "to", out)
