# Chat export: Stage 3 (RPCA)


## User

So the stage is set for stage 3


## Claude

> *[Bash] Show project layout and pipeline status*

Stage 3 is next: RPCA. I'll look at the existing code so the new module matches it.

> *[Bash] Read registration code and scripts*

> *[Bash] Read tuning and test scripts*

> *[Bash] Check RAM, metrics API and registration results*

> *[Write] C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\src\unripple\rpca.py*

Now the synthetic validation script (known L0 + S0, both square and tall-thin shapes, float64 and float32):

> *[Write] C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\test_rpca_synthetic.py*

> *[Bash] Run RPCA synthetic validation*

Solver passes: 10/10 cases, worst relative error on L is 6e-5 (float32), well under the 1e-3 target. Next, a runner for real registered stacks.

> *[Bash] Read clip list and registration averages*

> *[Write] C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\run_rpca.py*

> *[Bash] Smoke test RPCA runner on short James clips*

> *[Bash] Inspect partial RPCA results*

Two problems in the smoke test. RPCA took 377 s on a 30-frame clip, and S ends up 92% nonzero, so the "sparse" part is absorbing almost everything. I'm stopping the run to look into both.

> *[ToolSearch] *

> *[TaskStop] *

> *[Bash] Profile RPCA building blocks on a James clip*

> *[Edit] C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\src\unripple\rpca.py*

> *[Bash] Time RPCA on a registered James stack*

> *[PowerShell] Run full RPCA stage on all dev clips, logging to file*

Now updating pipeline.md and the README while it runs.

> *[Bash] Update pipeline.md and README for stage 3*

Stage 3 is partly done. The RPCA solver is written and passes its synthetic check, and the full run on your development clips is going in the background now.

**What's done:**
- **Solver** ([rpca.py](src/unripple/rpca.py)): implements the method from Lin et al., with λ = 1/√max(n, T) as in the plan. Colour channels share one model, so the RGB output stays consistent.
- **Synthetic check** ([test_rpca_synthetic.py](scripts/test_rpca_synthetic.py)): it recovered the known low-rank part in all 10 test cases. The worst error was 6e-5, well under the 1e-3 target, and it found the true rank every time. The cases include tall-thin matrices shaped like a registered video (many pixels, few frames).
- **Runner** ([run_rpca.py](scripts/run_rpca.py)): registers each clip with your frozen stage 2 setting, runs RPCA, and scores median, registered mean and RPCA on the same crop. It writes everything to `results/rpca/`.
- **Speed fix:** a 30-frame clip first took 377 s because of how the frame matrix was laid out in memory. After the fix it takes 27 s.

**First result, one short clip only (James BlueTiles, 30 frames):**

| Method | PSNR |
|---|---|
| Registered mean | 25.34 dB |
| RPCA | 25.17 dB |

The "sparse" part is 92% nonzero, so after registration the leftover distortion is spread across the whole image rather than sparse. It ends up in either the low-rank part or the sparse part, so RPCA may not beat the registered mean. That would match the plan's warning that the sparse part absorbs frame-specific detail, but one short clip isn't enough to say.

**Full run:** 14 James clips plus MFIR shallow (3 backgrounds × 4 amplitudes), all development data. I expect it to take about 1.5 h, mostly RPCA on the 199-frame MFIR clips (roughly 4 min each). To watch it:
```powershell
Get-Content "C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\results\rpca_run.log" -Wait
```

**When it finishes:** if RPCA doesn't beat the registered mean, the honest outcome is that RPCA is a baseline that loses to plain registration, which helps the case for fusion. The alternative is a small λ grid on the development split only (one setting for everything, as your split rule requires), run before scoring on the test set. I'll summarise the results once the run finishes. Stage 4 (fusion) doesn't depend on RPCA, so it can start in parallel.

I updated [pipeline.md](pipeline.md) (stage 3 marked in progress, boxes ticked) and added the stage 3 commands to the README.


## User

What is use of psnr vauel


## Claude

PSNR (peak signal-to-noise ratio) is a single number for how close an output image is to the ground truth, pixel by pixel. Higher is better.

**How it's computed** (in [metrics.py](src/unripple/metrics.py), with images in [0, 1]):

PSNR = 10 · log₁₀(1 / MSE), where MSE is the mean squared pixel difference between the output and the ground truth.

It's in decibels, so the scale is logarithmic. Each 10 dB more means 10× less squared error. Each 3 dB means about 2× less, and +1 dB is about 21% less.

**Rough guide for this project:**

| PSNR | What it looks like |
|---|---|
| < 20 dB | Clearly distorted or blurry (median on high/extreme waves) |
| 20–25 dB | Recognisable but soft or wobbly |
| 25–30 dB | Good; small errors visible on close inspection |
| > 30 dB | Very close to ground truth (registration on low amplitude: ~37 dB) |

**Why you use it:**
1. **Comparing methods on the same clip.** Registration on James clips averages 23.6 dB against 20.7 dB for the median, so the stage 2 gain is measurable.
2. **Tuning decisions.** The flow_sigma = 8 choice came from comparing PSNR gains on the dev set. The "within 0.2 dB means a tie" rule is stated in PSNR.
3. **Comparability with the papers.** The Shugaev benchmark [3] reports PSNR/SSIM/LPIPS, so your numbers can sit next to theirs.

**Its weaknesses, which matter here:**
- **It ignores structure.** A blurry image and a sharp but slightly shifted image can get the same PSNR. That's why you also report SSIM (structure) and LPIPS (perceptual similarity).
- **It's very sensitive to small global shifts.** A 1–2 px offset in the James ground truth cost up to 2.2 dB (`check_james.py`), even though the image looked right.
- **It rewards blur somewhat.** Averaging lowers squared error, so a smooth guess can beat a sharp one that is slightly misplaced. This is why sharpening in stage 4 should be reported with and without.

So read PSNR alongside SSIM. For example, registration on extreme amplitude beat the median on PSNR but lost on SSIM, which tells you the result was not clearly better.


## User

But registration visually was clearly way better


## Claude

You're right that registration looks much better, and that's a known weakness of PSNR, not a problem with your result. Here is a quick check with LPIPS, the perceptual metric your runs have been skipping (`--no-lpips`), on the images stage 2 already saved:

> *[Bash] Score saved median vs registered images with LPIPS*

> *[Bash] Check metric column names*

> *[Bash] Rerun LPIPS check with correct column name*

> *[Bash] Record LPIPS check in pipeline.md*

Your eyes are right. PSNR undersells registration because of how it scores sharp edges, and a perceptual metric shows the gap much more clearly.

I re-scored the images stage 2 already saved, this time with LPIPS. LPIPS is a perceptual distance, so lower is better.

| Data | PSNR median → registered | LPIPS median → registered |
|---|---|---|
| James clips | 20.7 → 23.6 dB | 0.427 → **0.198** (error halved) |
| MFIR low | 31.2 → 37.3 dB | 0.096 → 0.042 |
| MFIR mid | 22.4 → 28.0 dB | 0.355 → 0.143 |
| MFIR high | 18.6 → 20.1 dB | 0.550 → 0.425 |
| MFIR extreme | 16.0 → 16.9 dB | 0.625 → 0.652 (slightly worse) |

Registration has better LPIPS on 25 of the 29 clips. On the James clips, +2.9 dB "sounds small", but LPIPS halves, which matches what you saw.

**Why PSNR undersells it:**
- **Sharp edges slightly out of place are penalised twice.** If a sharp edge sits 1 px off, PSNR counts error where the edge is and again where it should be. A blurry median spreads the edge out, so its error per pixel is small everywhere. PSNR therefore rewards blur, which is the opposite of what you see.
- **Small global shifts cost a lot.** The James ground truth is offset by 1–2 px on several clips, which cost up to 2.2 dB with no visible difference.
- **The scale is logarithmic.** +3 dB already means half the squared error, so differences that look modest in dB are large.

**Changes I'd make:**
1. **Report LPIPS in the headline tables, next to PSNR/SSIM.** All your runs so far used `--no-lpips`. Leaving LPIPS out hides your strongest evidence, and the benchmark paper [3] reports it too.
2. **Show the comparison images in the report.** The `_comparison.png` panels make the point immediately.
3. **Be honest about extreme amplitude.** There, LPIPS and SSIM also say registration is not better. That is a genuine failure case for stage 7, not a metric artefact.

The results are saved in `results/registration/lpips_check.csv`, and I noted this in [pipeline.md](pipeline.md). The RPCA run is also going without LPIPS, but its images are saved, so I can score them the same way once it finishes.


## User

why would rpcs take 1.5hrs for 14 inputs?


## Claude

> *[Bash] Check per-clip timings so far*

It isn't 14 inputs. The run covers **26 clips**: the 14 James clips plus 12 MFIR clips (3 backgrounds × 4 amplitudes). Each clip is also registered again before RPCA runs. Timings so far:

| Clip type | Size | Registration | RPCA | Total |
|---|---|---|---|---|
| James (5 done) | 101 frames, 512×512–752, RGB | ~20–30 s | 100–170 s | ~2–3 min |
| MFIR (estimated) | 199 frames, 512×512, RGB | ~65 s | ~200–300 s | ~5 min |

So that's about 14 × 2.5 min + 12 × 5 min ≈ 1.5 h.

**Why each RPCA solve is slow.** The matrix D has one row per pixel per channel and one column per frame. For a James clip that is about 786k–1.15M rows × 101 columns, or 80–115 million numbers (~320–460 MB as float32). Each iteration makes about 10 full passes over matrices that size: the Gram product, the reconstruction, soft-thresholding, the residual, the dual update, and temporaries. The solver needs about 30 iterations to reach `tol=1e-6`. That's roughly 3–5 s per iteration, limited mostly by memory bandwidth rather than arithmetic.

**Ways to make it faster, biggest win first:**
1. **Looser tolerance (`tol=1e-4`).** The output is only the mean of L, which probably settles long before the residual reaches 1e-6. That should roughly halve the iterations. I'd check this on one clip first to see whether the image actually changes.
2. **Grayscale RPCA.** Scoring is in grayscale anyway, and it gives 3× fewer rows. The catch is that the RPCA output would no longer be RGB, which breaks the "methods return RGB" convention.
3. **Downscale to 256×256** (the proposal's runtime target). That's 4× fewer rows, but the results would no longer be directly comparable with stage 2's native-size numbers.
4. **In-place operations** to cut temporaries, maybe 1.5–2× faster with no change to the results.

I'd do 1 and 4: they don't change the method or the conventions, and together they could bring the run to roughly 30–40 min. Do you want me to stop the current run and make those changes, or let it finish (about 1.3 h left) and speed things up afterwards?


## User

So doing 1 and 4 is it actually ok, would it not change output at all?


## Claude

Option 4 won't change the output: it does the same arithmetic in the same order and only avoids extra copies. Option 1 will change the output somewhat, because stopping earlier gives a slightly different L. The question is whether the difference matters. I saved the BlueTiles 30-frame registered stack earlier, so I'll measure it:

> *[Bash] Compare RPCA output across stopping tolerances*

They are not exactly the same. Option 4 (in-place operations) gives the same output. Option 1 (looser tolerance) changes it, but by far less than you could see or measure. On the BlueTiles 30-frame stack:

| tol | Iterations | Time | PSNR | Max pixel change vs 1e-6 |
|---|---|---|---|---|
| 1e-6 (current) | 30 | 43 s | 25.1703 | — |
| 1e-5 | 25 | 29 s | 25.1703 | 0.00004 |
| **1e-4** | **20** | **18 s** | **25.1704** | **0.0003** |
| 1e-3 | 16 | 19 s | 25.1707 | 0.0015 |
| 1e-2 | 12 | 11 s | 25.1716 | 0.008, rank drops 14 → 9 |

At `tol=1e-4` the largest change at any pixel is 0.0003. One 8-bit grey level is 1/255 ≈ 0.004, so even the worst pixel moves by less than a tenth of a grey level. PSNR moves by 0.0001 dB and SSIM doesn't change. The solver spends its last 10 iterations tidying up how D is split between L and S, and those changes nearly cancel out when you average L over frames. At `1e-2` the rank changes, so stopping that early would actually change the solution.

**Correcting my earlier estimate:** 1e-4 saves about a third of the iterations, not half. With option 4 as well, a run would be roughly 1.5× faster, so about an hour rather than the 30–40 min I said.

**My recommendation:**
- **Let the current run finish** (about 1.2 h left). Restarting now would throw away the 5+ clips already done to save maybe 20–30 min. Its tight `1e-6` numbers also make a clean reference.
- **Use `tol=1e-4` plus in-place operations for later runs** (a λ grid, the test-split scoring, and stage 7 sweeps), where the saving adds up.
- **Keep the synthetic solver check at tight tolerance** (1e-6/1e-7). That test checks that the solver is correct, so it should converge fully.

I can make the in-place change in [rpca.py](src/unripple/rpca.py) now. The running job has already loaded its own copy of the code, so editing the file won't affect it.


## User

ok


## Claude

I'll copy the current solver first, so I can check that the in-place version gives bit-for-bit the same output.

> *[Bash] Save a copy of the current solver for comparison*

> *[Bash] Apply in-place buffers and tol 1e-4 default*

Now checking it's bit-for-bit identical to the old solver at the same tolerance, and timing both:

> *[Bash] Verify in-place solver matches old one exactly and time both*

Not identical, so I'll find out why before going further:

> *[Bash] Diagnose dtype difference between old and new solver*

> *[Edit] C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\src\unripple\rpca.py*

> *[Bash] Record speed changes in pipeline.md*

Both changes are in, and on the BlueTiles test clip RPCA now takes 12 s instead of 42 s, about 3.5× faster. I was wrong about one thing, though: option 4 (in-place operations) does change the output, very slightly.

**Why the output changed:** the old code was silently working in 64-bit floats. The step size μ is a NumPy 64-bit number, and under NumPy 2 rules that turns every 32-bit array it touches into 64-bit. So L, S and the temporaries were all 64-bit, using twice the memory and time. Writing into preallocated buffers keeps everything 32-bit, as I meant it to be from the start.

The difference this makes on the same clip and tolerance:

| | Old (accidental 64-bit) | New (32-bit, in place) |
|---|---|---|
| Time | 42 s | 21.5 s |
| Iterations / rank | 30 / 14 | 30 / 14 |
| PSNR | 25.1702769 | 25.1702771 |
| Max pixel difference | — | 3.4e-7 |

That's about 1/10,000 of a grey level, so it has no practical effect. Adding `tol=1e-4` brings it to 12 s.

**Checks:**
- The synthetic solver test still passes 10/10.
- Both changes are recorded in [pipeline.md](pipeline.md), and the comment in [rpca.py](src/unripple/rpca.py) explains the 64-bit trap.

**The run in progress** still uses the old code (64-bit, `tol=1e-6`), since it loaded the code before I edited it. It becomes the reference run. One thing to watch: being 64-bit, it needs roughly 6–8 GB at peak on the 199-frame MFIR clips. That should fit in 16 GB, but if it crashes with a memory error, rerun it with the new code.

Later runs (a λ grid, test-split scoring, stage 7 sweeps) will use `tol=1e-4` and the in-place solver by default.


## User

You are keeping an eye on and waiting for the outputs right


## Claude

> *[Bash] Check RPCA run progress*

> *[Bash] Summarise interim James RPCA results*

I'm not watching it continuously. I don't check in while the run is going; the system notifies me when the process exits, and then I'll pick up the results. I checked progress just now:

- **Done:** all 14 James clips, with no errors in the log.
- **Running:** the first of the 12 MFIR clips (199 frames each). I expect about 1–1.2 h more, mostly because this run still uses the slower 64-bit solver.

**Interim James results (development data):**

| Method | PSNR | SSIM |
|---|---|---|
| Median | 20.66 | 0.612 |
| Registered mean | 23.59 | 0.784 |
| RPCA | 23.48 | 0.789 |

On PSNR, RPCA is behind the registered mean by 0.11 dB on average, and ahead on only 2 of the 14 clips (clip by clip it ranges from −0.34 to +0.21 dB). Its SSIM is slightly higher. Under your 0.2 dB rule, that's a tie: RPCA adds nothing clear over plain registration on these clips. It also takes 35–170 s extra per clip. So far, this matches the smoke test.

When the run finishes, I'll add the MFIR breakdown by amplitude and score the saved images with LPIPS. I'll also update the stage 3 check in pipeline.md. To watch the run yourself:

```powershell
Get-Content "C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\results\rpca_run.log" -Wait
```


## User

why do I feel like rpca is not helping


## Claude

You're right, and it isn't a bug. With the way our pipeline is built, RPCA has very little room to help.

**The key identity.** At convergence D = L + S, one column per registered frame. Our RPCA output is the mean of L over frames, so:

> RPCA output = mean(registered frames) − mean(S) = **registered mean − mean(S)**

RPCA can only change the result by the time-average of the sparse part. It helps only if S captures errors that don't cancel out when averaged.

**Why mean(S) is close to zero here:**
1. **The leftover error is dense, not sparse.** After registration, what remains is small misalignment spread over the whole image. S ends up 84–93% nonzero on most clips, so the "sparse errors" assumption is violated.
2. **That error is roughly zero-mean.** Residual wobble pushes an edge left in one frame and right in another. The plain mean already averages that out, and RPCA can't do it better.
3. **RPCA can't sharpen.** Blur in the registered mean comes from the same edge sitting in slightly different places across frames. That variation goes into L (we see rank 25–57 out of 101), and averaging L reproduces the same blur.
4. **There's nothing sparse to remove.** RPCA's real strength is truly sparse outliers such as sun glints, caustics, or a fish swimming past. The MFIR clips are rendered without them, and the James clips have few.

**Why it helped Oreifej et al.:** their registration was weaker, which left larger outliers, and their footage had real glints. Ours already comes from tuned registration (+3.4 dB over the median), so the easy wins are gone. That's why the result is a tie (−0.11 dB on James, under your 0.2 dB rule), not a loss.

**What this means for the project.** This is a useful finding, not a failure. RPCA is the baseline to beat, and it shows that averaging-based cleanup has nothing left to give after good registration. It also explains why stage 4 should work differently: lucky-patch fusion picks the frames that are sharp at each location instead of averaging all of them, so it can recover detail that any mean (including mean of L) blurs away. The plan already says not to feed RPCA into stage 4.

**My recommendation:** report stage 3 as is, once the MFIR numbers are in, and move on to fusion. If you want to give RPCA a fair chance first, the cheapest option is a 3-value λ grid on the dev split (a larger λ makes S genuinely sparse). The more faithful option is Oreifej's loop, which re-registers the frames to the low-rank template. I wouldn't spend more than an hour on either.


## User

is it done? anything to do in stage 3


## Claude

> *[Bash] Check whether RPCA run finished*

> *[Bash] Show interim MFIR RPCA results*

> *[Bash] Record interim stage 3 results in pipeline.md*

Not yet: 18 of the 26 clips are done, with no errors so far. The remaining 8 MFIR clips should take about 40 minutes.

**Interim MFIR results (background 0 only so far):**

| Amplitude | Registered PSNR | RPCA PSNR | Registered SSIM | RPCA SSIM |
|---|---|---|---|---|
| low | 35.21 | 35.05 | 0.988 | 0.988 |
| mid | 26.35 | 26.26 | 0.923 | 0.926 |
| high | 18.53 | 18.03 | 0.624 | 0.634 |
| extreme | 15.49 | 15.07 | 0.479 | 0.511 |

The pattern matches James. RPCA loses 0.1–0.5 dB of PSNR, and the loss grows with amplitude. It gains a little SSIM, most at extreme amplitude, where it also beats the median on SSIM and registration doesn't. That fits RPCA trading a bit of pixel accuracy for smoother structure. It also costs about 4 minutes per clip.

**What's left in stage 3:**
1. **Finish the run.** This happens automatically; I'll summarise all 26 clips when I'm notified.
2. **Score the saved RPCA images with LPIPS.** That's a few minutes and makes it consistent with the stage 2 check.
3. **Close the stage 3 check honestly.** The plan expected "an Oreifej-style gain over the registered mean", and that check fails. I'll record it as a negative result with the reason: the RPCA output equals the registered mean minus mean(S), and mean(S) is close to zero after good registration.
4. **Score once on the test split.** Stage 2 has test numbers (32 clips), so the ablation ladder needs RPCA on the same clips. There are no tuned settings, so the protocol allows it. With the faster solver it's roughly 1–1.5 h in the background.
5. **Optional: a 3-value λ grid on dev.** I'd skip it. Even a fully sparse S would only remove outliers that these clips barely have.

I'd do 2 and 3 as soon as the run finishes, then start 4 in the background and begin stage 4 (fusion) while it runs. I've added the interim numbers to [pipeline.md](pipeline.md). Should I go ahead with that plan?


## User

shouldnt we run it again after this current run is over since the code changed


## Claude

You don't need to rerun it for correctness, but there's a fair reproducibility argument for it.

**Why the numbers won't really change.** The only differences are the accidental 64-bit precision and the looser stopping tolerance. On the test clip, together they moved the output by at most 0.0003, about a tenth of a grey level, and PSNR by 0.0001 dB. Your decision rule works in steps of 0.2 dB, about 2000× larger. If anything, the current run is the more precise one: 64-bit, tighter tolerance.

**Why a rerun still has some value.** Results in a report should come from the code as it stands now, so anyone running `run_rpca.py` gets your numbers. Right now the dev numbers would come from an older version. Also, I measured the size of the change on one 30-frame clip only, not on full-length 199-frame clips.

**My recommendation:**
1. **When the current run finishes, spot-check two full-length clips with the new code**: one James clip and one MFIR clip, about 5 min. If PSNR/SSIM match to about 0.001, the claim holds on real data, and the current run can stay as the dev result. I'd note in [pipeline.md](pipeline.md) which code version produced it.
2. **If they don't match**, I'll rerun the whole dev set with the new code. That's about 40 min now that the solver is faster, and I'll work out why they differ.
3. **The test-split run will use the new code either way**, so the headline test numbers come from the current code.

If you'd rather be strictly reproducible regardless, a full rerun is cheap enough now (about 40 min in the background), and I can run it right after the current run instead of the spot check. Which do you prefer?


## User

I feel like the rpca is having visible difference for high and extreme cases


## Claude

Let me look at the actual images rather than argue from the numbers.

> *[Bash] List saved RPCA images for high and extreme*

> *[Bash] Compare registered vs RPCA images at high and extreme with LPIPS and zoom crops*

> *[Read] C:\Users\saias\AppData\Local\Temp\claude\c--Users-saias-OneDrive-Desktop-IIITH-DIP-Sem-Project\961907d0-d6bb-4e79-a67d-0dce923dfe2d\scratchpad\zoom_high.png*

> *[Read] C:\Users\saias\AppData\Local\Temp\claude\c--Users-saias-OneDrive-Desktop-IIITH-DIP-Sem-Project\961907d0-d6bb-4e79-a67d-0dce923dfe2d\scratchpad\zoom_extreme.png*

> *[Bash] Record high/extreme RPCA finding in pipeline.md*

You're right, and I was wrong earlier to call RPCA "not helping" across the board. At high and extreme amplitude it does visibly help.

Below are zoomed crops from the centre of background 0 at high amplitude. The panels are: ground truth | registered | RPCA | difference ×4.

![high](C:\Users\saias\AppData\Local\Temp\claude\c--Users-saias-OneDrive-Desktop-IIITH-DIP-Sem-Project\961907d0-d6bb-4e79-a67d-0dce923dfe2d\scratchpad\zoom_high.png)

Registered shows ghost copies: a doubled lamppost, a faint second pole and smeared edges. RPCA removes most of them. At extreme amplitude it clears the ghost haze from the sky:

![extreme](C:\Users\saias\AppData\Local\Temp\claude\c--Users-saias-OneDrive-Desktop-IIITH-DIP-Sem-Project\961907d0-d6bb-4e79-a67d-0dce923dfe2d\scratchpad\zoom_extreme.png)

**LPIPS (lower is better) agrees with what you see:**

| Amplitude | Median | Registered | RPCA | PSNR, RPCA vs registered |
|---|---|---|---|---|
| high | 0.492 | 0.371 | **0.321** | −0.50 dB |
| extreme | 0.549 | 0.604 | **0.547** | −0.43 dB |

At extreme amplitude, registration is worse than the median on LPIPS and SSIM. RPCA is the only method that matches or beats the median on both.

**Why my earlier explanation broke down here.** The idea that RPCA output = registered mean − mean(S) ≈ registered mean holds at low/mid amplitude and on James. At high/extreme, registration fails on some frames, and those frames leave ghost copies. A ghost appears in only a few frames, so it is sparse in time, which is exactly the kind of error RPCA is built to remove. The difference between the two images is large here: 0.047 per pixel on average at extreme, about 12 grey levels.

**Why PSNR still drops.** Removing ghosts leaves crisper edges, and where an edge is slightly misplaced, PSNR punishes it more than a smeared one. It's the same effect that made registration look weak on PSNR earlier.

**Revised verdict for stage 3:**
- **Low, mid and James:** a tie. Registration already did the work.
- **High and extreme:** a real perceptual gain (LPIPS, SSIM, visual) despite lower PSNR.

This so far comes from one MFIR background, so I'll score LPIPS on all 12 MFIR clips when the run finishes (19 of 26 clips done) before concluding. It also matters for stage 4 and the report: at high amplitude, fusion needs to beat RPCA on LPIPS, not just the registered mean on PSNR. I've updated [pipeline.md](pipeline.md) with this correction.


## User

is it done
?


## Claude

> *[Bash] Check RPCA run progress*

Almost. All 26 planned clips are finished. The clip list also includes the 3 small demo GIFs, and 2 of those remain (about 2 min). In the meantime I'll score LPIPS on everything that's done:

> *[Bash] Score LPIPS for all finished RPCA clips*

> *[Bash] Add --tag output option and check run status*

One demo clip is left. I'll queue the new-code run so it starts as soon as the old one writes its final summary:

> *[Bash] Wait for old run, then run RPCA with new code*

> *[Bash] Record full LPIPS results and queued comparison*

The old run is on its last demo clip and will finish within a couple of minutes. The new-code run is queued to start automatically right after.

**Full LPIPS results from the old run** (lower is better):

| Group | Median | Registered | RPCA | RPCA better LPIPS |
|---|---|---|---|---|
| James | 0.427 | 0.198 | **0.182** | 14/14 |
| MFIR low | 0.096 | 0.042 | **0.041** | 2/3 |
| MFIR mid | 0.355 | 0.143 | **0.136** | 3/3 |
| MFIR high | 0.550 | 0.425 | **0.386** | 3/3 |
| MFIR extreme | 0.625 | 0.652 | **0.618** | 3/3 |

RPCA has the better LPIPS on 26 of 27 clips and the better SSIM in every group, but PSNR is lower by 0.07–0.54 dB. So, as you suspected, RPCA does help perceptually, most of all at high and extreme amplitude. Only PSNR says otherwise.

**The comparison run:**
- The new code (32-bit, `tol=1e-4`) writes to `results/rpca_new/`, so the reference results are kept.
- I expect about 40 min, since the solver is faster.
- To watch it: `Get-Content "C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\results\rpca_new_run.log" -Wait`

**What counts as "too different", fixed now before seeing the results:** I'll keep the new code only if every clip is within 0.01 dB PSNR and 0.001 SSIM of the old run, and no pixel differs by more than 1/255. If any clip fails, I'll restore the old solver from the copy I saved and keep only the `--tag` option.

I'll do the comparison when I'm notified that the run has finished. [pipeline.md](pipeline.md) has these results and the rule.

> *[Bash] Show old run summary and confirm new run started*

The reference run finished cleanly (exit 0, all 29 clips). The new-code log doesn't exist yet, so I'm checking that the queued run actually started:

> *[Bash] Check whether queued new-code run started*

The queued run has started: the log was created and Python is running. My earlier check just ran before the file existed. I'll compare the two runs when it finishes.

**Final old-code results (all clips):**

| Group | Median | Registered | RPCA | RPCA − registered |
|---|---|---|---|---|
| James | 20.66 / 0.612 | 23.59 / 0.784 | 23.48 / 0.789 | −0.11 dB |
| MFIR low | 31.25 / 0.944 | 37.36 / 0.984 | 37.24 / 0.984 | −0.12 dB |
| MFIR mid | 22.44 / 0.726 | 28.01 / 0.915 | 27.94 / 0.918 | −0.07 dB |
| MFIR high | 18.59 / 0.568 | 20.06 / 0.621 | 19.52 / 0.628 | −0.54 dB |
| MFIR extreme | 16.03 / 0.506 | 16.89 / 0.480 | 16.54 / 0.508 | −0.35 dB |

Values are PSNR (dB) / SSIM. RPCA added about 4–5 min per MFIR clip in this run.

These match the LPIPS picture. RPCA has slightly lower PSNR everywhere, slightly higher SSIM, and better LPIPS on 26 of 27 clips, with the clearest gains at high and extreme amplitude.

> *[Bash] Compare old vs new RPCA run outputs*

My comparison script had a bug (`row.clip` is a pandas method). Fixing it:

> *[Bash] Compare old vs new RPCA outputs per clip*

> *[Bash] Record old-vs-new result and stage 3 check status*

The new code stays. On all 29 clips it matches the old code within your limits: PSNR differs by at most 0.0009 dB, SSIM by at most 0.00002. It runs RPCA 3.1× faster, 1520 s instead of 4730 s in total. Results from the current code are in `results/rpca_new/`, and the per-clip comparison is in `results/rpca_new/old_vs_new.csv`.

The saved images differ by at most 1 grey level, which is just 8-bit rounding. The rank of L is lower on some clips (for example Checker 52 → 32), so quote ranks as measured at `tol=1e-4`.

**Stage 3 so far (development data):**
- **PSNR:** RPCA is 0.07–0.54 dB below the registered mean in every group.
- **Perceptual:** RPCA has better LPIPS on 26 of 27 scored clips and better SSIM in every group.
- **By amplitude:** it's essentially a tie at low/mid and on James. At high and extreme amplitude it's a clear visual gain, because it removes the ghost copies from frames where registration failed.

[pipeline.md](pipeline.md) is updated, with the stage 3 check marked as mixed.

**Still open in stage 3:**
1. **LPIPS on the new-code images** in `results/rpca_new/`, about 5 min. The LPIPS numbers above came from the old run's images.
2. **Score once on the test split** (backgrounds 8–15, 32 clips), so RPCA is in the ablation ladder next to stage 2's test numbers. It has no tuned settings, so this is allowed, and it should take about 1–1.5 h in the background.

Should I run both, and start on stage 4 (fusion) while the test run goes?


## User

Since the code is changed ca nthe results/rpca be generated through code in my repo. only rpca_new can be generated i assume


## Claude

You're right. `results/rpca/` came from the old solver (64-bit, `tol=1e-6`), which is no longer in the repo; the only copy is a temporary file in my scratchpad. Running `python scripts/run_rpca.py` now reproduces `results/rpca_new/`, not `results/rpca/`.

I'll make `results/rpca/` the current-code output, so the default command reproduces it, and move the old run into an archive folder rather than deleting it. That keeps the record of the old-vs-new check and can be undone:

> *[Bash] Archive old RPCA results and make new run canonical*

> *[Write] C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\scripts\score_saved.py*

> *[Bash] Regenerate LPIPS tables with the new script*

My filter hid the table rows, since they also start with the dataset names. Reading the CSVs directly:

> *[Bash] Show regenerated LPIPS tables*

> *[Bash] Check registration results match current code*

> *[Bash] Update pipeline.md paths and README commands*

You assumed right: only the new run could be reproduced from your repo. Now `results/rpca/` holds the current-code output, and `python scripts/run_rpca.py --no-lpips` reproduces it.

**What I changed:**
- **The current-code run is now `results/rpca/`.** I moved the new run's folder there and its log is now `results/rpca_run.log`.
- **The old run is archived in `results/archive/rpca_oldcode/`.** A README there says it is not reproducible and is kept only as the reference for the old-vs-new check (`old_vs_new.csv` is there too). Delete the folder if you don't want it.
- **The LPIPS tables are now made by code in the repo.** I had produced both `lpips_check.csv` files with one-off inline commands, so they had the same problem. The new [score_saved.py](scripts/score_saved.py) scores images a stage has already saved: `python scripts/score_saved.py registration` or `python scripts/score_saved.py rpca`. I regenerated both tables with it.
- **The registration results are also current.** `results/registration/` scores exactly the same as the registration `run_rpca.py` just did with today's code: a 0.0 dB difference on all 29 clips.

**Regenerated RPCA results:** the numbers match the earlier ones to 3 decimals. RPCA beats the registered mean on LPIPS on 28 of 29 clips. That's up from 26 of 27 because all 3 demo clips are now included, and they improve from 0.562 to 0.512.

[pipeline.md](pipeline.md) now points at the new paths, and the README lists the `score_saved.py` command.

The open items for stage 3 are unchanged: scoring once on the test split, then moving on to fusion.


## User

In readme.md can you update how to run tuning of registration and this
Make it minimal, follow the way readme looks now


## Claude

> *[Read] C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\README.md*

> *[Edit] C:\Users\saias\OneDrive\Desktop\IIITH\DIP\Sem_Project\unrippling\README.md*

I'll check the tuning commands against how the runs were actually done:

> *[Bash] Check flags used in past tuning runs*

I updated the [README](README.md) in its existing style: short sections, each a code block with a one-line comment per command.

- **Registration:** added the synthetic-warp check and `score_saved.py registration`.
- **New "Registration tuning (dev split only)" section** with three commands: the 50-frame dev grid, the full-length check, and the single test-split run with the frozen setting. I checked their flags against the saved tuning results (σ 8/12/16 with mean averaging, 199 frames; test with σ 8 only), so they reproduce what was actually run.
- **Robust PCA:** dropped "(stage 3)" from the heading to match the other headings, and added the LPIPS scoring command.


## User

so rpca is almost 0 help


## Claude

It's small, but not zero. How small depends on which metric you look at and how strong the waves are:

| Group | PSNR, RPCA vs registered | LPIPS, registered → RPCA | For scale: registration's LPIPS gain over the median |
|---|---|---|---|
| James | −0.11 dB | 0.198 → 0.182 (−8%), 14/14 clips | 0.427 → 0.198 (−54%) |
| MFIR low | −0.12 dB | 0.042 → 0.041 (−2%) | −56% |
| MFIR mid | −0.07 dB | 0.143 → 0.136 (−5%) | −60% |
| MFIR high | −0.54 dB | 0.425 → 0.386 (−9%) | −23% |
| MFIR extreme | −0.35 dB | 0.652 → 0.618 (−5%) | +4% (worse) |

**What that means:**
- **Compared with registration, RPCA's help is small.** Registration cuts perceptual error by about half, and RPCA then removes another 2–9%. The heavy lifting has already been done before RPCA runs.
- **It isn't noise.** RPCA beats the registered mean on LPIPS on 28 of 29 clips, and on SSIM in every group, so the small gain is consistent.
- **It matters most where registration fails.** At extreme amplitude, registration is worse than the median, and RPCA is what brings it back below the median. The ghost copies you noticed at high amplitude are the visible part of that.
- **It costs something.** PSNR drops slightly everywhere, and RPCA adds about 1–1.5 min per clip on top of registration.

For the report, I'd put it as: RPCA adds a small, consistent perceptual gain on top of good registration, mainly by removing ghosts at high amplitude, and no PSNR gain.

That makes it a fair baseline for stage 4. Fusion has to beat RPCA on LPIPS at high amplitude, not just the registered mean on PSNR.


## User

I need to export this chat


## Claude

> *[Bash] Locate session transcript and read resume-here block*

> *[Bash] Find pipeline.md location*

> *[Bash] Read Resume here block*

> *[Bash] Search for resume section*

I'll convert this session's saved transcript into a readable Markdown file:

> *[Bash] Convert session transcript to Markdown*
