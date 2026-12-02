# Chat export: MFIR wave profiles (what they are, what was tested)

## User

The data in wave_profiles folder, is it videos, which can be used?

## Claude

> *[Bash] Locate `wave_profiles`, count files, check sizes*

> *[Bash] Inspect `.npy` shapes and find references in the code*

> *[Bash] List profiles, frame counts, and the loader code in `src/unripple/data.py`*

No, they aren't videos, but they can be used. Each folder holds **water-surface normal maps**, which the code renders into distorted videos.

**What's in there** (`unrippling/data/mfir/wave_profiles/`)
- 4 wave types (`Ocean_waves`, `Ripples`, `Shallow_waves`, `Sine_waves`), each with 4 profiles (`profile_1`, `_2`, `_6`, `_10`).
- Each profile has 200 `.npy` frames, 3,200 files and 9.4 GB in total.
- Each frame is a `(512, 512, 3)` float32 array: the x, y, z components of the surface normal at each pixel for one moment in time. A sample frame's values run from about −0.41 to 1.0.

**How they become videos**
You combine a profile with a clean background image from `data/mfir/backgrounds/`. `load_mfir` in `unrippling/src/unripple/data.py` does this:

```python
from unripple.data import load_mfir
clip, gt = load_mfir("background_08.png", "ocean", "profile_10", amplitude="low", device="cuda")
# clip: (199, 512, 512, 3) distorted video, gt: clean ground-truth image
```

It applies the refraction model from the benchmark's `gen_video` to bend the background through each frame's surface. So one profile with any of the 30 backgrounds and 4 amplitudes gives you a distorted clip with exact ground truth. That is how the MFIR benchmark and the stage 7 sweep produced their clips.

**One discrepancy:** `pipeline.md` says only `profile_6` and `profile_10` were extracted for each wave type, but `profile_1` and `profile_2` are now on disk too. That's 16 profiles, not 8. Each new profile folder is complete (200 frames), and `mfir_profiles()` picks them up automatically.

## User

Did we test on every single one?

## Claude

> *[Bash] Check which profiles, backgrounds and amplitudes `results/sweep/metrics.csv` covers*

> *[Bash] Search all results for `profile_1` / `profile_2`; read `mfir_extract_dev.log`*

> *[Bash] Check profiles in the other runs and the notes in `pipeline.md`*

No. Every profile on disk has been used in some run, but none of the runs covers every combination. The 16 local profiles are also only part of the dataset.

**Which profiles went where**

| Profiles | Used in | Backgrounds | Amplitudes | Clips |
|---|---|---|---|---|
| `profile_6`, `profile_10` (all 4 wave types) | **Main test sweep** (`results/sweep/`) | 08, 10, 12, 14 | all 4 | 128 clips × 6 methods (768 rows), 199 frames |
| `profile_1`, `profile_2` (all 4 wave types) | **Dev only**: wave diagnosis (`results/wave_diagnosis/`) | 03, 04, 05 | ripple and sine: all 4; shallow and ocean: high and extreme only | 72 clips, **50 frames** |
| `profile_1`, `profile_2` | **Dev only**: reference test (`results/reference_test/`) | 03 | all 4 | 144 rows |

Profiles 1 and 2 were extracted on purpose as a separate dev set, so methods could be tuned without touching the test clips. That's why they aren't in the sweep, and it's also why `pipeline.md` only lists 6 and 10 in its data inventory.

**Not tested:**
- **Profiles 3, 4, 5, 7, 8, 9** of each wave type: 24 of the 40 profiles. They're in the downloaded archive at `C:/mfir_archive` but haven't been extracted. Extracting them takes about 2–3 minutes and about 0.6 GB per profile.
- **Most backgrounds:** the test sweep used 4 of the 30.
- **The benchmark's official subset** (`subset.pickle`, 960 clips). Its published numbers are measured on that subset. Our sweep follows the same protocol but on different clips, and only 4 (background, profile) pairs overlap. So our numbers can't be compared to theirs directly.

If you want results that compare directly to the paper, the next step is running the 960-clip official subset. Going by the sweep's runtime, that's roughly a day of compute. A smaller option is to extract the remaining profiles and widen the sweep.
