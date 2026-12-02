"""Align a calm-take label reference (_1) to the rippled window (_2, frames 240-439); save plates, warp and overlay.

usage (repo root): PYTHONPATH=. python label_align.py <window_dir> <out_dir>
Reference = temporal median of _1 frames 200-259 (calm, sharp, 1 s) cropped 1400x1400 at (824, 420) -> 256x256.
Target    = temporal median of the 200 rippled frames, loaded exactly as the pipeline loads them.
Fit: ECC affine, coarse-to-fine (64, 128, 256), on images windowed around the bottle so that background differences
(different lighting between the takes) do not drive the fit.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from utils.data_loader import load

win, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
SIZE = 256
ROI = (55, 155, 8, 214)  # rows, cols (t, b, l, r) around the bottle in the 256x256 crop

NF = int(sys.argv[3]) if len(sys.argv) > 3 else 200
frames, _ = load("checker", NF, SIZE, source=win)
tgt = np.median(frames, 0).astype(np.float32)

cap = cv2.VideoCapture("vids/20261202_152111_1.mp4")
cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
ref_frames = []
for _ in range(60):
    ok, f = cap.read()
    g = cv2.cvtColor(f[420:1820, 824:2224], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    ref_frames.append(cv2.resize(g, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
ref = np.median(np.stack(ref_frames), 0).astype(np.float32)

t, b, l, r = ROI
win2d = np.zeros((SIZE, SIZE), np.float32)
win2d[t:b, l:r] = np.outer(np.hanning(b - t), np.hanning(r - l)) ** 0.25


def prep(im):
    m = (im * win2d).sum() / win2d.sum()
    return ((im - m) * win2d).astype(np.float32)


warp = np.eye(2, 3, dtype=np.float32)
cc = None
for scale in (4, 2, 1):
    s = SIZE // scale
    T = cv2.resize(prep(tgt), (s, s), interpolation=cv2.INTER_AREA)
    I = cv2.resize(prep(ref), (s, s), interpolation=cv2.INTER_AREA)
    w = warp.copy()  # warp is kept in full-resolution units; ECC runs in the units of the current scale
    w[:, 2] = warp[:, 2] / scale
    cc, w = cv2.findTransformECC(T, I, w, cv2.MOTION_AFFINE,
                                 (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6), None, 5)
    warp = w.copy()
    warp[:, 2] = w[:, 2] * scale
    print("scale", scale, "cc", round(float(cc), 4), flush=True)

aligned = cv2.warpAffine(ref, warp, (SIZE, SIZE), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP).clip(0, 1)
valid = cv2.warpAffine(np.ones_like(ref), warp, (SIZE, SIZE), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP) > 0.999


def corr(a, b):
    a, b = a[t:b_, l:r].ravel(), b[t:b_, l:r].ravel()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


b_ = b
c_before, c_after = corr(ref, tgt), corr(aligned, tgt)
print(f"ROI correlation before {c_before:.3f} after {c_after:.3f}; ROI inside valid warp: {bool(valid[t:b, l:r].all())}")
np.save(out / "reference_label_aligned.npy", aligned)
np.save(out / "window_median.npy", tgt)
ov = np.dstack([tgt, aligned, tgt])  # magenta = target only, green = reference only
cv2.imwrite(str(out / "overlay.png"), cv2.resize((np.clip(ov[..., ::-1], 0, 1) * 255).astype(np.uint8), (768, 768), interpolation=cv2.INTER_NEAREST))
cv2.imwrite(str(out / "aligned_ref.png"), (aligned * 255).astype(np.uint8))
cv2.imwrite(str(out / "target_median.png"), (tgt * 255).astype(np.uint8))
json.dump(dict(roi=ROI, ecc_cc=float(cc), corr_before=c_before, corr_after=c_after, warp=warp.tolist(),
               ref_frames="_1 frames 200-259", ref_crop="x=824,y=420,1400px"), open(out / "label_alignment.json", "w"), indent=1)
