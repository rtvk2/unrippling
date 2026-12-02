"""Score the 8 reconstructions of the rippled window on the bottle-label region against the aligned calm-take reference.

usage (repo root): PYTHONPATH=. python label_score.py <run_id> <align_dir> <fig_dir>
Reads  stage_*/results/20261202_152111_2_f240/<run_id>/..., <align_dir>/reference_label_aligned.npy
Writes comparison/results/20261202_152111_2_f240/<run_id>/{metrics_label.csv,reference_label_aligned.npy,label_alignment.json}
and per-method grayscale PNG crops of the scored region into <fig_dir> for the report figure.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from utils.metrics import lpips, psnr, ssim

ROOT = Path.cwd()
DS = sys.argv[4] if len(sys.argv) > 4 else "20261202_152111_2_f240"
RUN, align, fig = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
fig.mkdir(parents=True, exist_ok=True)
info = json.load(open(align / "label_alignment.json"))
t, b, l, r = info["roi"]
ref = np.load(align / "reference_label_aligned.npy")

stages = [("stage_1", "mean.npy", "mean", "Temporal mean"), ("stage_1", "median.npy", "median", "Temporal median"),
          ("stage_2", "reconstructed.npy", "of_avg", "Farnebäck average"),
          ("stage_3", "optical_flow/reconstructed.npy", "of_rpca", "Farnebäck RPCA"),
          ("stage_4", "optical_flow/v2/reconstructed.npy", "of_v2", "Farnebäck fusion V2"),
          ("stage_5", "reconstructed.npy", "f_avg", "Fourier average"),
          ("stage_3", "fourier/reconstructed.npy", "f_rpca", "Fourier RPCA"),
          ("stage_4", "fourier/v2/reconstructed.npy", "f_v2", "Fourier fusion V2")]


def save(name, im):
    cv2.imwrite(str(fig / f"{name}.png"), (np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8))


rows = []
y = ref[t:b, l:r]
save("ref", y)
for st, rel, key, label in stages:
    im = np.load(ROOT / st / "results" / DS / RUN / rel)
    x = im[t:b, l:r]
    rows.append(dict(method=label, psnr=float(psnr(x, y)), ssim=float(ssim(x, y)), lpips_vgg=lpips(x, y)))
    save(key, x)
    print(rows[-1], flush=True)

out = ROOT / "comparison/results" / DS / RUN
pd.DataFrame(rows).to_csv(out / "metrics_label.csv", index=False)
shutil.copy(align / "reference_label_aligned.npy", out / "reference_label_aligned.npy")
shutil.copy(align / "label_alignment.json", out / "label_alignment.json")
print("WROTE", out)
