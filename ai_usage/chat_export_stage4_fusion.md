# Chat export: Stage 4 (lucky patch fusion)

## User

What needs to be done next?

## Claude

> *[Read] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Glob] *

Stage 3 (Robust PCA) is finished, tested on the test split and closed. The next step is **Stage 4, lucky patch fusion (block D)**. `fusion.py` doesn't exist yet, and this is the stage your schedule marks as your own method.

## Next: Stage 4 fusion
1. **Write `src/unripple/fusion.py`.** It takes the registered stack and the final template from stage 2. Don't use the RPCA output as input, as your notes say. It splits the image into 32×32 patches with 50% overlap, scores every patch in every frame, keeps the top-k frames for each patch location (about 10–20% of T), takes a score-weighted average, and blends the overlapping patches with a Hann window.
2. **Score terms:**
   - sharpness, measured against the template, not on its own;
   - template similarity, by NCC;
   - flow stability.

   Normalise each term per patch location across frames before combining them. For flow stability, `register()` must return the last round's flows. Check whether it already does.
3. **Optional unsharp-mask sharpening.** Report results with it and without it.
4. **Tune on the dev split only, with small grids:** patch size 16/32/64, k, and the score weights. Freeze the settings, then score the test split once. This is the same procedure as stages 2 and 3.
5. **Check that has to pass:** fusion beats registered mean at low amplitude on the benchmark. Also report LPIPS and SSIM. RPCA's gain only showed up on those two metrics, not on PSNR, and fusion may behave the same way.

## Other open items, lower priority
- **Block A:**
  - The full MFIR archive download and profile extraction are still pending. You need them for the "unseen water" set and the sweep across wave types in stage 7. This can run in the background now while you write fusion code; it takes about 3.5–4 h.
  - Baselines haven't been run on all clips.
  - The 256×256 resize isn't implemented. You only need it for the runtime table.
- **Block B:** 5–6 registration rounds were never tested, because 4 is at the edge of the grid. This only needs revisiting if time allows.
- **Block E:** `scripts/run_pipeline.py` with `--method`. It's easiest to write once fusion exists, so that all methods share one entry point.

I'd start `fusion.py` now and start the archive download in the background at the same time. Should I begin?

## User

" archive download in the background" what do you mean

## Claude

> *[PowerShell] Show free disk space per drive*

I meant the step in block A of `pipeline.md` that's still unchecked: "Full archive downloaded and verified". So far you only have one profile, `Shallow_waves/profile_6`, which you streamed earlier. Stage 7 needs more than that. It runs the distortion sweep over all 4 wave types (ocean, shallow, sine, ripple), and the "unseen water" test set uses profiles other than the one you tuned on. To get them, you download the full MFIR benchmark archive from Zenodo: 4 parts, 43.8 GB in total.

The script for this already exists:
```
python scripts/fetch_external.py download --dest <dir> --connections 16
```
Zenodo limits each connection to about 0.35 MB/s, so the script opens 16 connections in parallel. Even so, the download took 3.5–4 hours when measured. It resumes if interrupted and checks the MD5 of each part.

By "background" I meant starting it now as a separate process and writing the stage 4 fusion code while it runs. It's network-bound, so it won't slow your machine. You'd follow its progress in a log file, for example with `Get-Content results\mfir_download.log -Wait`. Once it finishes, the second step extracts the profiles from the downloaded files:
```
python scripts/fetch_external.py mfir --archive <dir> --types ocean shallow sine ripple --max-profiles 1000 --budget-gb 200
```

**Two things to decide before starting:**
- **Where to save it.** Your project is in **OneDrive**. A 44 GB download there would also upload to the cloud and could fill up your OneDrive storage. I'd use a folder outside OneDrive, such as `C:\data\mfir_archive`.
- **Disk space.** C: has 277 GB free. You need 44 GB for the archive plus up to 200 GB for the extracted profiles. That fits, but leaves little to spare. A smaller budget like `--budget-gb 100`, or deleting the archive after extraction, would leave more room.

Should I start the download into `C:\data\mfir_archive`?

## User

IS it  possible to turn a folder off on onedrive

## Claude

> *[Read] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\src\unripple\paths.py*

Not in a clean way. If you untick a folder in OneDrive's **Settings → Account → Choose folders**, OneDrive also deletes it from this PC; that option is for keeping files in the cloud only, not on the laptop. Some workarounds exist, but none fits well here:

- **Pause syncing** only lasts 2, 8 or 24 hours, then sync starts again.
- **"Free up space"** still uploads the files first and only removes the local copy afterwards.
- **Excluding file types** from upload is available only through admin policy, mainly on work or school OneDrive accounts. It works by file extension, not by folder.

So the usual fix is to **keep large data outside OneDrive** and point the code at it. Your code makes that easy because every data path comes from [paths.py](unrippling/src/unripple/paths.py). For example, I could change line 5 to:

```python
import os
DATA = Path(os.environ.get("UNRIPPLE_DATA", r"C:\data\unrippling"))
```

With that, the archive and the extracted profiles both go to `C:\data\unrippling`, and OneDrive never sees them. The code and results stay in OneDrive and keep syncing as before.

It's also worth checking the `data/mfir` folder you already have inside the project. OneDrive has probably been syncing it. If it's large, I can move it to the new location along with this change.

Should I make that change to `paths.py` and move the existing data?

## User

where do you wanna download it?

## Claude

> *[PowerShell] Measure existing data folder sizes and check C:\data*

I'd put everything under one new folder outside OneDrive, `C:\data\unrippling`:

```
C:\data\unrippling\
├── mfir_archive\   the 4 downloaded parts (43.8 GB); can be deleted once extracted
└── mfir\           the extracted profiles and backgrounds that the code reads
```

`C:\data` doesn't exist yet, so nothing there would be overwritten. It's on the C: drive, which has 277 GB free.

Your current `data\mfir` folder (profile_6 and the 16 backgrounds) is only 0.6 GB. I'd move it into `C:\data\unrippling\mfir`, so all MFIR data lives in one place and the code finds it through `paths.py`.

The steps would be:
1. Point `DATA` in [paths.py](unrippling/src/unripple/paths.py) at `C:\data\unrippling`.
2. Move the existing `data\mfir` there.
3. Check that a loader still finds profile_6.
4. Start the download into `C:\data\unrippling\mfir_archive` in the background. It writes to `results\mfir_download.log`, and you can follow it with `Get-Content results\mfir_download.log -Wait`. It should take about 3.5–4 hours.

Should I go ahead, or would you prefer another location?

## User

Right now how much of data am I running it on?

## Claude

All your runs so far use **one water-motion profile** (MFIR `Shallow_waves/profile_6`) plus the James clips. That's 0.6 GB of MFIR data.

| Set | Clips | What's in it |
|---|---|---|
| **Dev** | 29 | MFIR shallow profile_6 with backgrounds 0–2 × 4 amplitudes (12 clips), the 14 James clips, and 3 demo GIFs (Ocean_extreme) |
| **Test** | 32 | MFIR shallow profile_6 with backgrounds 8–15 × 4 amplitudes (scored once per stage) |
| **Unused** | — | Backgrounds 3–7 |

The MFIR clips are 512×512 and you use 199 frames of each. Every MFIR clip is made from the same profile, so they all share one water motion; only the background image and the amplitude change.

That's why the full download matters. Right now your MFIR results cover:
- **one wave type** (shallow) out of 4; ocean, sine and ripple are untested;
- **one water motion**, so the test split checks new backgrounds but not new water. The "unseen water" set in your split rule is still empty.

For the stage 4 fusion work, the current data is enough: you develop and tune on the same dev set as stages 2 and 3. The download is only needed for stage 7 (the sweep across wave types and the unseen-water numbers). That makes it a "start it at some point" job, not something blocking you now.

## User

It took me hours to run just 0.6 GB, say I download 43 gb how will I be able to runi t

## Claude

Download size and run time aren't linked here, so you won't have to process 43 GB.

**Why it's not 70× longer.** A run's time depends on how many **clips** you process, not on how many GB are on disk. Each MFIR clip is built from one water profile plus one background image. The 43 GB archive holds many profiles of each wave type. After downloading, you extract and run only the subset you choose (`--max-profiles`, `--budget-gb`).

**Where your hours went.** Mostly tuning, not data size:
- Stage 2 tuning ran a whole grid of settings (50 min + 63 min).
- RPCA is the slowest stage, at about 86 s per clip.
- Each clip also spends about 70 s building the MFIR clip from its profile and background, plus time for LPIPS and saving.

The stage 3 test run measured about 3.3 minutes per clip with everything included (32 clips in 1 h 47 min). Settings are frozen now, so the stage 7 runs are a **single pass**, with no grid.

**A realistic "unseen water" set for stage 7:**

4 wave types × 2 profiles × 4 backgrounds × 4 amplitudes = **128 clips**

| Methods run | Time per clip | Total |
|---|---|---|
| Median + registration + fusion | ~2 min | ~4 h |
| + RPCA + LPIPS | ~3.5 min | ~7–8 h |

That's a single overnight run, logged so you can check progress. If it's too much, use 1 profile per wave type and the total halves.

**Ways to make it faster, if needed:**
- Save each built clip once instead of rebuilding it from profile + background (about 70 s) every time it's loaded.
- Run several clips in parallel across CPU cores. Each clip is independent.
- Skip RPCA on the unseen set, or run it only on high and extreme amplitudes, the only levels where it helped.

So the plan is: download everything once (unattended, no CPU cost), extract only about 2 profiles per wave type, and run that subset once in stage 7 after fusion is frozen. I'd start the download now, extract later, and keep working on fusion meanwhile. Should I set that up?

## User

So in the above reply you nevere said about running all median, registration etc on all 43 gb idu

## Claude

That's right: I'm not suggesting you run median, registration and the rest on all 43 GB, and you don't need to.

**Why you don't need all of it.** The archive exists so people can choose what to test on. For your report, stage 7 needs:
- every **wave type** (ocean, shallow, sine, ripple);
- all 4 **amplitudes**;
- a few **profiles you haven't seen** (water motion you never tuned on).

A couple of profiles per wave type cover all three. More profiles of the same wave type mostly repeat the same result and narrow the error bars a little. They add no new findings.

**What running everything would cost.** One profile with all 16 backgrounds and 4 amplitudes is 64 clips. At about 3.5 minutes per clip, that's about **4 hours per profile**. The archive has many profiles per wave type, so running all of them would take days to weeks of CPU time. That isn't worth it for a semester project.

**Why download the whole archive then?** Zenodo serves it as 4 large compressed files. To get the other wave types, you have to download the parts that contain them anyway. The plan is:

1. **Download** the archive once. This only uses the network, not the CPU.
2. **Extract** about 2 profiles per wave type.
3. **Run** all methods once on that subset, about 128 clips overnight.
4. **Delete** the archive if you need the disk space back.

If even that is too slow, use 1 profile per wave type with fewer backgrounds. That's about 2 hours, and it still covers every wave type and amplitude.

## User

Dont I already have many profiles

## Claude

> *[PowerShell] List MFIR data folders, file counts and sizes*

No. You have exactly **one** profile, as the `data\mfir` folder shows:

```
data\mfir\
├── backgrounds\                          32 files (the 16 backgrounds), 12 MB
└── wave_profiles\
    └── Shallow_waves\
        └── profile_6\                    200 files (one per frame), 600 MB
```

What looks like "many" are the **combinations**. Every MFIR clip you've run is profile_6 combined with a different background and amplitude:

- 16 backgrounds × 4 amplitudes = 64 possible clips from that one profile;
- you used 12 of them for dev, 32 for test, and left 20 unused.

All 64 have the **same water motion**. Only the image underneath and the amplitude change. That's why the earlier download only got one profile: it was run with `--types shallow --max-profiles 1`.

So right now the "unseen water" test set is empty, and ocean, sine and ripple waves are untested. To fill those gaps you need more profiles, and that's what the archive download is for.

## User

lets do fusion for now, and run it on the outputs we already have, we can download later and run everything at once for the rest

## Claude

> *[Read] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\src\unripple\registration.py*

> *[Read] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_rpca.py*

> *[PowerShell] List results folders, rpca outputs and scripts*

Fusion needs the registered frame stack and the flows. The existing runs only saved the final images, so I'll check how clips are loaded before designing the script.

> *[Read] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\tune_registration.py*

> *[Read] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_baselines.py*

> *[Read] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\src\unripple\metrics.py*

> *[Bash] Inspect data loaders, RAM, CPU count, rpca metrics header*

> *[Bash] Check Python environment and how runs were launched*

I'll write the cache script first so registration runs in the background while I write `fusion.py`.

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\src\unripple\paths.py*

> *[Write] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\cache_registered.py*

> *[Bash] Register all 29 dev clips once and cache stacks*

Registration caching is running (`results/cache_registered.log`). Now the fusion module:

> *[Write] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\src\unripple\fusion.py*

> *[Write] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\test_fusion_synthetic.py*

> *[Bash] Run fusion sanity tests; show cache progress*

> *[Write] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Bash] Smoke-test fusion ladder on clips cached so far*

> *[Bash] Inspect smoke metrics rows for median/rpca*

> *[Bash] Check reference RPCA metrics lookup*

The bug: `ref.clip` resolves to pandas' built-in `DataFrame.clip` method, not the `clip` column. I'll switch to bracket access.

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Bash] Re-run fusion smoke test after fix*

With default settings, fusion is **below** the registered mean on the first 8 James clips (−0.8 dB PSNR on average, slightly lower SSIM). Before tuning, I'll look at the images to see why.

> *[Read] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\results\fusion_smoke\james2019\Eye_comparison.png*

The full comparison is too small to judge at this scale, so I'll crop one region and enlarge it.

> *[Bash] Crop registered/fusion/gt region of Eye clip*

> *[Read] C:\Users\saias\AppData\Local\Temp\claude\9e0ded31e3079505\cc03d42f-968c-458a-a190-5741799cd15a\scratchpad\eye_crop.png*

> *[Bash] Score cached clips with LPIPS for the fusion ladder*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

Stage 4 is written and runs end to end. On the 14 James clips scored so far, fusion is visibly sharper than the registered mean but scores lower on PSNR. Before running the tuning grid, you need to decide which metric picks the setting.

**What I built:**
- **[fusion.py](src/unripple/fusion.py):** the lucky patch fusion. It scores every frame's patch at each location on three terms: sharpness, similarity to the template, and flow stability. It keeps the best 15% of frames and blends patches with a Hann window so there are no seams.
- **[cache_registered.py](scripts/cache_registered.py):** registers each dev clip once and caches the result in `C:\unripple_cache`, outside OneDrive. That way each fusion run takes about 8 s per clip instead of a minute. It's in the background, 15 of 29 clips done; the remaining MFIR clips take about 70 s each, so about 18 minutes are left. Follow it with `Get-Content results\cache_registered.log -Wait`.
- **[run_fusion.py](scripts/run_fusion.py):** runs the ablation ladder, or the tuning grid with `--grid`.
- **[test_fusion_synthetic.py](scripts/test_fusion_synthetic.py):** two synthetic tests, both passing. Keeping every frame with uniform weights reproduces the plain mean exactly. Frames with corrupted regions go from 28.5 dB (mean) to 47 dB with fusion.

**First results, default settings, the 14 James clips (MFIR still caching):**

| | Registered | Sharpness only | + similarity | + flow | + sharpening |
|---|---|---|---|---|---|
| PSNR (dB) | **23.96** | 22.79 | 23.24 | 23.29 | 22.87 |
| LPIPS (lower is better) | 0.209 | 0.208 | 0.174 | 0.165 | **0.160** |

Each added term helps. The Eye crop showed the smeared letters are gone, but a few faint ghost fragments appear where a badly registered frame was chosen. PSNR drops by about 0.7 dB. That's the same PSNR-versus-perceptual split you saw with RPCA.

**Decision needed.** Stage 2 was tuned on PSNR. If the fusion grid also ranks settings by PSNR, it will push toward keeping more and more frames, which turns fusion back into the registered mean. Options:
- **A, which I recommend:** rank by LPIPS, but rule out any setting that loses more than about 0.5 dB PSNR against the registered mean.
- **B:** rank by PSNR, which keeps stage 2's rule.
- **C:** report both, with one best setting by PSNR and one by LPIPS.

The same choice decides what "fusion beats registered mean at low amplitude" means for the stage 4 check.

LPIPS is slow on the CPU, so for A the grid would rank all settings by PSNR and SSIM first and compute LPIPS only on the top ~20. That should take about an hour once caching finishes. Which option should I use?

## User

go with A, My laptop has GPU, you can try using it

## Claude

> *[Bash] Check GPU, torch CUDA support, cache progress*

> *[Bash] Time fusion terms, fuse, metrics and LPIPS per setting*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\src\unripple\metrics.py*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

I left a leftover expression in that loop; cleaning it up:

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Bash] Test grid summary; check CUDA torch wheel availability*

The selection logic works on test data: settings that lose too much PSNR rank last. Checking which CUDA builds of PyTorch exist for your version:

> *[Bash] Check CUDA torch wheels for cu130 and cu128*

The CUDA 13.0 build of PyTorch 2.14.1 is available (`+cu130`), and your NVIDIA driver (581.31) supports it. Caching is at clip 20 of 29, with about 10 minutes left. When it finishes, I'll do the following:

1. Install `torch 2.14.1+cu130`. It's a ~3 GB download that replaces the CPU build. Same version, so nothing else should change, and `load_mfir` still runs on the CPU.
2. Check that LPIPS gives the same number on GPU and CPU.
3. Start the full grid in the background (204 settings × 29 clips, every setting scored with LPIPS). Expected time is about 1 hour, logged to `results/fusion_grid.log`.

I'll continue automatically when caching completes.

Caching finished. Before installing the CUDA build, I'll record a CPU LPIPS value to compare against afterwards.

> *[Bash] Confirm cache complete and record CPU LPIPS reference*

> *[Bash] Install CUDA 13.0 build of torch and torchvision*

> *[Bash] Verify CUDA works and LPIPS GPU matches CPU*

> *[Bash] Recheck GPU LPIPS with TF32 disabled*

Turning TF32 off makes the GPU result exactly match the CPU (difference 0.0) at 0.16 s per image. I'll put that in `metrics.py` and start the grid.

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\src\unripple\metrics.py*

> *[Bash] Run fusion tuning grid on dev clips with GPU LPIPS*

While the grid runs, I'll record the decisions in `pipeline.md`:

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Bash] Wait for first grid clip to finish and show its timing*

The grid is running at about 77 s per James clip. The MFIR clips have twice as many frames and will be slower, so expect **about 45–60 minutes** in total.

To follow it:
```
Get-Content results\fusion_grid.log -Wait
```

**Done so far:**
- Caching finished: 29 dev clips, 3.5 GB in `C:\unripple_cache`, outside OneDrive.
- The GPU works: I installed the CUDA build of the same PyTorch version, `2.14.1+cu130`. LPIPS takes 0.16 s per image instead of about 4 s.
- With NVIDIA's default reduced-precision mode (TF32), GPU LPIPS differed from the CPU value by 4e-4. I turned it off in [metrics.py](src/unripple/metrics.py). The GPU now gives exactly the same number as the CPU, so earlier LPIPS scores stay comparable.
- Criterion A is fixed in the grid summary and written in `pipeline.md` before seeing any results. Among settings that lose at most 0.5 dB PSNR against the registered mean, the one with the best average LPIPS wins. The stage 4 check is read the same way.

When the grid finishes, I'll report the chosen setting. After that, the remaining steps are the full ladder with LPIPS on the 29 dev clips, caching and scoring the test split once, and the stage 4 check.

## User

the images have db and ssim, should they be high or low?

## Claude

Both numbers should be **high**. They measure how close the image is to the ground truth.

| Number in the label | Meaning | Better is | Rough scale |
|---|---|---|---|
| **dB** (PSNR) | Pixel-by-pixel error against the ground truth | **Higher** | Below 20 dB is poor; 25–30 is decent; above 35 is very close |
| **SSIM** | Similarity of local structure (edges, contrast) | **Higher** | 0 to 1; 1.0 means identical |
| **LPIPS** (in the CSVs, not the images) | Perceptual distance from a neural network | **Lower** | 0 means identical |

For example, the Eye labels read registered **26.42 dB / 0.939** and fusion **25.17 dB / 0.930**. By those two numbers fusion is slightly worse. In the enlarged crop, though, fusion was clearly sharper. That's the PSNR blind spot discussed earlier: a sharp edge sitting a pixel off counts as error twice, while a blurry average spreads the error out and scores higher. That's why fusion is tuned on LPIPS, with PSNR as a limit on how much may be lost.

## User

fusion patch is supposed to be over best impreovement

## Claude

I'm not sure which of two things you mean. Each needs a different answer:

**1. Fusion should be judged against the best method so far, not only the registered mean.** That's a fair point. RPCA is currently the best on LPIPS (James 0.182 vs registered 0.198 on the full dev run), so beating the registered mean alone isn't enough to claim an improvement. The grid has to keep the registered mean as its reference, since that's what fusion builds on. But I can make the stage 4 check stricter: fusion must also beat **RPCA** on LPIPS, without losing more PSNR than allowed. On the 14 James clips scored so far, fusion with default settings reaches LPIPS 0.165 against RPCA's ~0.18, so it would currently pass, before any tuning.

**2. Fusion should run on top of the best output, the RPCA result.** Your plan says not to do this (Stage 3 notes: "do not feed the RPCA output into stage 4"). RPCA's sparse part removes exactly the frame-specific sharp detail that fusion selects. Its low-rank part is close to a blurred average, so every frame would look alike and there would be nothing "lucky" left to pick. Fusion therefore takes the registered frames as input, which is the same input RPCA gets, and the two are compared side by side as competing methods.

Which did you mean? If it's the first, I'll add RPCA as a second reference in the stage 4 check and the summary tables once the grid finishes.

## User

Mostly fusion sharpen is worse than fusion, but the images in fusion in db and ssim are worse than rpca, check results in rpva

## Claude

I'll compare fusion and RPCA clip by clip on all three metrics. RPCA's LPIPS scores are stored in a separate file (`lpips_check.csv`).

> *[Bash] Inspect RPCA LPIPS file format*

> *[Bash] Compare fusion, sharpened fusion, RPCA per James clip*

> *[Bash] Inspect James shift-check output and helpers*

> *[Bash] Rescore James clips after undoing fixed GT shift*

You're right on both counts. The fix for the James misalignment didn't explain it, so my guess was wrong.

**1. Sharpening mostly hurts.** Across the 13 James clips, adding sharpening lowers PSNR on 11 (−0.4 dB on average) and SSIM on 9. It improves LPIPS on only 8, by 0.005 on average. The current strength (`--sharpen 0.5`) also amplifies noise and the ghost fragments. I'll test lower strengths (0.1–0.3) in the final ladder. If it still doesn't help, it gets reported as "sharpening doesn't help" and left out of the final method. That counts as a valid ablation result.

**2. Fusion is below RPCA on PSNR and SSIM.** On James (13 clips), fusion at default settings scores:

| | Registered | RPCA | Fusion |
|---|---|---|---|
| PSNR (dB) | **23.96** | 23.48 | 23.28 |
| SSIM | 0.777 | **0.788** | 0.774 |
| LPIPS (lower is better) | 0.209 | 0.182 | **0.165** |

Fusion beats RPCA on PSNR on only 3 of 13 clips and on SSIM on 4. It beats RPCA on LPIPS on 12 of 13.

I suspected the James clips' 1–2 px misalignment with their ground truth, since fusion loses most on exactly those clips. After undoing that shift, **the gap stays**: fusion 23.62 dB vs registered 24.17 vs RPCA 24.09. Eye has almost no shift and still loses 1.2 dB. So the cause is in fusion itself. Two likely reasons:
- **More noise.** Keeping 15% of frames means averaging 15 James frames instead of 101, so random noise and small leftover warps average out less.
- **Ghost fragments.** At a few locations a badly registered frame scores well and gets chosen, which is what the Eye crop showed.

Fusion does win on PSNR on the least-distorted clips (BlueTiles, BrickWall, Small) and on MFIR low (+2 dB).

**What this means:** these are untuned defaults, and the grid is testing exactly these causes. A larger frac keeps more frames, so less noise. More weight on similarity filters out ghosts. If no setting reaches RPCA's PSNR/SSIM within the 0.5 dB rule, the honest result is that **fusion and RPCA trade off**: fusion is perceptually sharper, while RPCA is smoother and slightly more accurate pixel by pixel. That's still a valid finding for the report.

I'll add RPCA as a second reference in the summary tables when the grid finishes.

## User

Lets run on all, not just james clips, maybe we can see some diff

## Claude

I'll run the default-settings ladder on all 29 dev clips: James, MFIR at all 4 amplitudes, and the demo clips. It takes about 5 minutes and can run alongside the grid. First, the ladder needs to read RPCA's LPIPS scores from `lpips_check.csv`, because RPCA's own `metrics.csv` doesn't have them.

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Bash] Run default fusion ladder on all 29 dev clips*

That error is mine: `ref` had already been replaced by the loaded table. Fixing it:

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Bash] Run default fusion ladder on all 29 dev clips*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

Running on all 29 clips shows a clear pattern: **fusion wins at low and mid distortion and loses at high and extreme.** The James clips sit in the mid-to-high range, which is why they looked mixed.

These are the default-setting results (registered / RPCA / fusion; best in bold):

| Group | PSNR (dB) | SSIM | LPIPS (lower is better) |
|---|---|---|---|
| MFIR **low** | 37.36 / 37.24 / **38.64** | 0.984 / 0.984 / **0.990** | 0.044 / 0.041 / **0.021** |
| MFIR **mid** | **28.01** / 27.94 / 27.79 | 0.915 / 0.918 / **0.922** | 0.150 / 0.136 / **0.106** |
| MFIR **high** | **20.06** / 19.52 / 18.72 | 0.621 / **0.628** / 0.597 | 0.428 / 0.386 / **0.364** |
| MFIR **extreme** | **16.89** / 16.54 / 15.86 | 0.480 / **0.508** / 0.374 | 0.653 / **0.618** / 0.628 |
| James | **23.59** / 23.48 / 22.89 | 0.784 / **0.789** / 0.780 | 0.199 / 0.182 / **0.156** |
| Demo (extreme) | **18.89** / 18.34 / 17.99 | 0.555 / **0.579** / 0.472 | 0.563 / **0.512** / 0.528 |

**What it shows:**
- **Low amplitude: fusion is best on every metric.** PSNR is +1.3 dB over the registered mean and LPIPS is halved. That already passes the stage 4 check, even by PSNR alone. I'll tick it once the setting is frozen.
- **Mid amplitude: fusion is best on SSIM and LPIPS** and only 0.2 dB below on PSNR, within the 0.5 dB rule.
- **High and extreme: RPCA stays best.** There, registration fails on some frames. Averaging all frames hides those errors, but picking only a few exposes them as ghost fragments, which matches the Eye crop. This is a clear breakdown point for stage 7 of the report: lucky selection only works when registration is mostly reliable.
- **Each term in the ladder helps.** Similarity and flow improve LPIPS in every group, and they also improve PSNR at low and mid.
- **Sharpening at strength 0.5 hurts.** At low amplitude it drops PSNR from 38.64 to 33.52 dB, because it amplifies noise in an image that's already sharp. It helps LPIPS only a little at mid and high. I'll test smaller amounts and drop it if none of them help.

The grid is still running, at about 86 s per clip; MFIR clips will take longer. It will show whether keeping more frames (larger frac) or weighting similarity more narrows the loss at high and extreme. The results are recorded in `pipeline.md`.

## User

what grid, are we not running on mfir

## Claude

> *[Bash] Check fusion grid progress*

Yes, we're running on MFIR. Two different runs use the same 29 dev clips, and both include MFIR:

**1. The ladder (finished, the table above).** One fixed default setting (32 px patches, keep 15% of frames, all terms weighted equally), run on all 29 clips:
- 14 James clips
- **12 MFIR clips**: shallow profile_6, backgrounds 0–2 × low/mid/high/extreme
- 3 MFIR demo clips (ocean, extreme)

The MFIR rows in that table come from this run.

**2. The grid (still running in the background).** This is the tuning step. It tries **204 settings** on the same 29 clips to find the best one:
- patch size 16 / 32 / 64
- fraction of frames kept: 5 / 10 / 20 / 30%
- 17 combinations of score weights

It processes clips in order, and **James comes first**. It's on clip 9 of 29 now. The 12 MFIR clips and the 3 demo clips come after the James clips. MFIR clips have twice as many frames, so expect about 30–40 more minutes.

Once it's done, criterion A picks one setting for all clips. Then I re-run the ladder with that setting, compare it with this default run, and score the test split once.

## User

I am going to sleep, will leave the laptop on, get done with it, with best measures, just add choices and stuff to pipeline so even when I open a new chat it still has some context

## Claude

I'll take it from here. First, two things that can safely start now: keeping the laptop awake for the night, and caching the test split. Caching the test clips doesn't score anything, so it doesn't break the rule that the test split is scored only once.

> *[Bash] Keep Windows from idle-sleeping for 6 hours*

> *[Bash] Cache registered stacks for the 32 test clips*

While those run, I'll add the sharpening-strength sweep. It uses the same selection rule and runs on the chosen setting after the grid:

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Bash] Show main() of run_fusion.py*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Bash] Syntax-check run_fusion.py and show help*

Now a "resume here" section at the top of `pipeline.md`, so a new chat has the context. I'll keep it updated as each step finishes.

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Write] C:\Users\saias\.claude\projects\c--Users-saias-OneDrive-Desktop-IIITH-DIP-Sem-Project\memory\project_resume_section.md*

> *[Bash] Add memory index line; check progress of both runs*

Everything for the night is set up. The rest runs in sequence, and I'll continue automatically as each step finishes.

**Running now:**
- **Tuning grid:** 14 of 29 clips done. The MFIR clips are left, about 40 more minutes.
- **Test-split caching:** 32 clips, about 1 hour. It only registers the test clips; nothing is scored yet.
- **Keep-awake:** a helper process blocks Windows idle sleep for 6 hours and reverts by itself after that. If the laptop runs on battery, keep it plugged in.

**What happens next, automatically:**
1. When the grid finishes, I pick the setting using rule A, written down in `pipeline.md` before the grid ran.
2. I test sharpening strengths 0 / 0.1 / 0.25 / 0.5 on that setting, under the same rule.
3. I freeze the result as the default in `run_fusion.py`.
4. I run the dev ladder with the frozen setting, then score the test split **once**.
5. I record every number, choice and reason in `pipeline.md` and tick the stage 4 boxes.

**For new chats:**
- `pipeline.md` now has a **"Resume here"** section at the top: the current step, environment (CUDA PyTorch, the cache in `C:\unripple_cache`), what data is on disk, the postponed archive download, and what comes next.
- I also saved a memory pointing to that section, so a new chat reads it first.

The logs are in `results\` (`fusion_grid.log`, `cache_registered_test.log`) if you want to check them in the morning.

## User

Can i lock the laptop?

## Claude

Yes, locking is fine. Press **Win + L**.

- **Locking** only shows the login screen. Background processes keep running, and so do the grid, the caching and my keep-awake helper.
- **Don't** close the lid, choose Sleep or Hibernate, or shut down. Closing the lid usually puts the laptop to sleep, and that would pause everything. If you need the lid closed, first set **Control Panel → Power Options → Choose what closing the lid does → "Do nothing"** for "Plugged in".
- **Keep it plugged in.** On battery, Windows may sleep or throttle the CPU anyway.

The screen may turn off after a while, which is fine; the keep-awake helper only blocks sleep, not the display timeout.

> *[Bash] Show grid summary output*

The grid is done (48 min). Before freezing anything, I'll look at how the top candidates do in each group:

> *[Bash] Per-group gains for key grid settings at patch 32*

> *[Bash] Sweep unsharp amount on the chosen fusion setting*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Bash] Show run_ladder body to edit*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Bash] Run dev ladder with frozen fusion setting*

> *[Bash] Crop registered/RPCA/fusion/GT panels for an MFIR high clip*

> *[Read] C:\Users\saias\AppData\Local\Temp\claude\9e0ded31e3079505\cc03d42f-968c-458a-a190-5741799cd15a\scratchpad\high_crop.png*

> *[Bash] Score frozen fusion once on the test split*

The test results match dev. Counting per-clip wins for the record:

> *[Bash] Count per-clip wins of fusion on dev and test*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_fusion.py*

> *[Bash] Locate pipeline.md lines to update*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

Two corrections. RPCA is also below the median at extreme (0.649 vs 0.654), so "only method" is wrong. And the tie-break rule was decided after the grid had run, which the notes should say honestly:

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Edit] c:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\pipeline.md*

> *[Bash] Re-run fusion tests; list outputs; cache size*

Everything is done, so the keep-awake helper isn't needed any more. Stopping it:

> *[ToolSearch] *

> *[TaskStop] *

Stage 4 is finished. Fusion was tuned on dev, frozen, and scored once on the test split. It has the best LPIPS of every method in every group, but it only gains PSNR at low distortion. The stage 4 check (beat the registered mean at low amplitude) passed on both dev and test.

**The frozen setting** uses only the flow score (frames where the water was locally flat), with 32 px patches, the best 5% of frames per patch, and no sharpening. Sharpness alone gets fooled by ghost copies and is worse than doing nothing. Adding sharpness and similarity to flow helps at low distortion but hurts at high, and the rule allows one setting for everything. That the physical "flat water" cue beat the image-based cues is a good point for the report.

**Test split** (registered / RPCA / fusion; LPIPS is better when lower):

| Amplitude | PSNR (dB) | LPIPS |
|---|---|---|
| low | 38.22 / 38.12 / **38.58** | 0.039 / 0.039 / **0.021** |
| mid | **28.92** / 28.91 / 28.57 | 0.120 / 0.115 / **0.079** |
| high | **20.20** / 19.77 / 19.30 | 0.442 / 0.414 / **0.348** |
| extreme | **17.33** / 16.91 / 16.76 | 0.667 / 0.649 / **0.585** |

- **LPIPS:** fusion beats both registered and RPCA on all 32 test clips.
- **PSNR:** fusion beats the registered mean on all 8 low-amplitude clips. At mid, high and extreme it loses 0.35–0.9 dB.
- **Dev vs test:** the gaps match closely, so there's no sign of overfitting.
- **Where it fails:** at high and extreme distortion, picking few frames sometimes picks a badly registered one, which shows as doubled edges. Example: the traffic light in `results/fusion/mfir_shallow_high/background_00_profile_6_comparison.png`.

**Decisions to know about:**
- **Sharpening is off.** Every strength, even 0.1, lost more than the 0.5 dB PSNR the rule allows, for almost no LPIPS gain.
- **Tie-break.** Patches of 16 and 32 px tied on LPIPS, so I picked 32 for its smaller PSNR loss. That tie-break was decided after seeing the grid, and `pipeline.md` says so.
- **Dropped score.** I dropped your planned "temporal variance of the flow" score. It's the same for every frame at a location, so it can't rank frames.
- **Number correction.** RPCA is not the only method below the median on LPIPS at extreme; `pipeline.md` now has the corrected numbers.

**Setup changes:**
- PyTorch is now the CUDA build, so LPIPS runs on your GPU and gives exactly the CPU values.
- The registered-stack cache in `C:\unripple_cache` is now **8.7 GB** (dev + test), outside OneDrive. You can delete it any time; `cache_registered.py` rebuilds it.
- I stopped the keep-awake helper.

Every number, decision and reason is in [pipeline.md](pipeline.md), with a **"Resume here"** section at the top, so a new chat can pick up from there. Next is block E: `scripts/run_pipeline.py` and the runtime table, then the MFIR archive download and the stage 7 sweep.

