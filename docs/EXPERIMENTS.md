# Experiments log: what we tried, including what didn't work

[HILL_CLIMB.md](HILL_CLIMB.md) says to log every run, failures included. `work/ledger.jsonl` records
the numbers, but it stays on your machine and it doesn't say *why* a lever lost. This page does. A
failed experiment is a result: it tells the next person what not to repeat, and under what conditions
it might be worth trying again.

## How to write up an experiment

Do this for every lever or tool you A/B, whether it wins or loses:

1. **Run it like any other lever.** Use the same window, a control, `--eval`, and `otrv bench --note`.
   Compare on the held-out views that both runs have.
2. **Save the evidence before you clean up `work/`:**
   - a still grid of real photo, control and candidate on a few held-out views, covering every
     camera type: front, back, pillar and repeater;
   - a GIF that flips between them, which shows blur and ghosting better than a still;
   - any plot that explains the result.

   Put the media in `docs/media/experiments/<name>/`. Keep each GIF under ~3 MB: 800 px wide is enough.
3. **Commit the scripts you used** to `docs/experiments/<name>/`, so the result can be reproduced. These
   are one-off tools, not part of `otrv`.
4. **Add an entry below:**
   - the question;
   - the setup;
   - a results table on the common views;
   - the media;
   - the verdict;
   - why it won or lost;
   - what would have to change to try again;
   - anything you found along the way;
   - your sources.

A lever that wins gets the same write-up, plus a change to the defaults in HILL_CLIMB.md.

## Log

| Date | Experiment | Verdict |
|---|---|---|
| 2026-11-28 | [LingBot-Map poses instead of COLMAP](#lingbot-map-poses-instead-of-colmap-2026-11-28) | Not adopted: front camera about even; side and back views blurrier |
| 2026-11-28 | [SIFT + LightGlue features with the global mapper](#sift--lightglue-features-with-the-global-mapper-2026-11-28) | Not adopted yet: front camera much sharper; back and right cameras worse. Found a scene cut inside the demo window |
| 2026-11-29 | [Global mapper with the current lens and rig held fixed](#global-mapper-with-the-current-lens-and-rig-held-fixed-2026-11-29) | Not adopted: a clean camera path, but the side and back cameras are still worse than the current model |
| 2026-11-30 | [RADIAL lens model (one focal length)](#radial-lens-model-one-focal-length-2026-11-30) | **Adopted** (#43, with the global-mapper retry in #42): as sharp as the best lucky run, on every frame |
| 2026-11-30 | [Difix-cleaned novel views fed back into training](#difix-cleaned-novel-views-fed-back-into-training-2026-11-30) | Small, consistent win (18 of 24 views better); not in the pipeline yet |

---

### LingBot-Map poses instead of COLMAP (2026-11-28)

**Question.** COLMAP placed only 449 of the 720 frames in the 6-camera, 20 s demo window, and on the
front camera only frames 0 to 74. [LingBot-Map](https://github.com/Robbyant/lingbot-map) is a
feed-forward streaming 3D reconstruction model: from a plain image sequence it predicts each frame's
camera pose, intrinsics and depth, and confidence for that depth. Does it give Brush better cameras
than COLMAP, and so a sharper splat?

**Setup.**
- Model: LingBot-Map v1 (Apache-2.0) at commit `62234bf`. It ran on Apple MPS, on an M4 with 32 GB, at
  about 1.8 s per frame, so a 120-frame camera took about 3.6 min. The upstream demo needs CUDA. Our
  inference script (`docs/experiments/lingbot-map/lb_infer.py`) gets it running on MPS:
  - casts the 3D RoPE tables from complex128 to complex64;
  - runs the aggregator in fp16 under autocast;
  - cuts the KV window from 64 frames to 24 frames, and uses a keyframe interval of 2, so it fits in RAM.
- Each camera ran as its own monocular stream.
- Candidate (`lb_poses.py`):
  - **Kept from COLMAP:** intrinsics, distortion, and the rig (each camera's mounting relative to the
    front camera).
  - **Replaced with LingBot-Map:** every frame's rig pose, taken from LingBot-Map's front-camera path.
    That path was Sim3-aligned to COLMAP's front-camera centres with RANSAC, which found 41
    of 75 frames consistent (RMSE 0.92% of path length).
  - **Initial points:** LingBot-Map's confident non-sky front depth (155k points), replacing COLMAP's
    points (`lb_poses.py` was later updated to exclude `holdout.plan(...).held` frames; the Nov 28 run
    below predates that filter, and LingBot-Map still lost to COLMAP).
  - **Coverage:** all 720 frames get a pose.
- Training and scoring: both runs used `otrv recon --skip-sfm --eval --steps 30000` and Brush v0.3.0
  with the same seed. They were scored on the 30 held-out views they share (`ab_views.py`: masked PSNR
  and LPIPS against the same ground truth).
- Rejected first attempts:
  - **Every camera's own LingBot-Map path, combined into a fitted rig.** On the wide side cameras the
    model estimated a horizontal field of view of about 22°, far narrower than the real lenses, and
    their paths were unusable.
  - **A road-plane rig estimate.** It produced asymmetric pillar angles of 76° and -46°, which are
    physically implausible.

**Results** (same 30 held-out views, 30k steps):

| | COLMAP (control) | LingBot-Map poses |
|---|---|---|
| PSNR, higher is better | **19.06 dB** | 17.81 dB |
| LPIPS, lower is better | **0.418** | 0.513 |
| Views where it has the lower LPIPS | 27 | 3 (all front camera) |
| Frames with a pose | 449 / 720 | 720 / 720 |

![Each held-out view flips between the real photo, the COLMAP-posed splat and the LingBot-Map-posed splat, labelled with LPIPS and PSNR. Front views are close; back, pillar and repeater views are much blurrier with LingBot-Map poses](media/experiments/lingbot-map/flip.gif)

![Grid of four held-out views (front, back, left pillar, right repeater). Columns: real photo, COLMAP-posed splat, LingBot-Map-posed splat](media/experiments/lingbot-map/ab-grid.jpg)

Per-view scores: [`per-view-scores.json`](experiments/lingbot-map/per-view-scores.json).

![Top view of the front-camera path. LingBot-Map and COLMAP agree for frames 0 to 40, then the two paths separate](media/experiments/lingbot-map/front-path.png)

**Verdict: not adopted.** On the front camera it was about even with COLMAP: three front views were
slightly sharper, with cleaner lane lines. Every back, pillar and repeater view had a worse LPIPS, and some
were close to a smear.

**Why it lost.**
- **It is a monocular, ordinary-lens model.** Tesla's pillar, repeater and back cameras are strongly
  distorted wide lenses. LingBot-Map mis-estimates their intrinsics, so their own paths can't be
  used.
- **Using one camera's path for all six is inconsistent.** COLMAP's rig was solved jointly with
  COLMAP's own path. Putting LingBot-Map's front path under that rig misplaces the side cameras
  slightly, and Brush blurs what it can't make consistent.
- **The two front paths split after frame 40.** We don't know which one is right: neither is ground
  truth. COLMAP renders those views sharper, so LingBot-Map drift is likely.

**Try again if:**
- a multi-camera or rig-aware version of the model appears;
- the footage comes from cameras with ordinary, less extreme lenses;
- you want poses for frames COLMAP drops, used only to *initialise* COLMAP rather than replace it.

**Found along the way: a black frame crashes Brush.** The original frame
`left_repeater/00074.jpg` in this clip is almost black: mean brightness 28.8 out of 255, standard
deviation 5.7. In COLMAP it is image 432. (The next experiment shows why: frame 74 is black in all
six cameras, because the clip fades out between two different drives.) Brush v0.3.0 fails on it with "IO error while loading
dataset: early eof", and it fails on every try, so the retry added in #38 doesn't help. Re-encoding
the frame or renumbering it doesn't help either. Replacing its pixels with frame 73's fixes the load.
The real fix is for `otrv prep` to detect fades and scene cuts, and keep the window on one side of them.

![Frame 74 of the left repeater: nearly black](media/experiments/lingbot-map/black-frame-left-repeater-74.jpg)

**Reproduce** (scripts in [`docs/experiments/lingbot-map/`](experiments/lingbot-map/)):

```sh
# LingBot-Map v1 checkout + checkpoint per its README; then, per camera:
python lb_infer.py work/<name>/images/front front.npz --device mps
# COLMAP model as TXT, then the candidate model with LingBot-Map poses:
colmap model_converter --input_path work/<name>/sparse/0 --output_path coltxt --output_type TXT
# work/<candidate>: a copy of work/<name> without sparse/, dense/ and dense_base/
python lb_poses.py coltxt front.npz work/<name> model/
uv run python -c "from pathlib import Path; from tsplat import recon; recon.undistort(Path('work/<candidate>'), Path('model'))"
# remove left_repeater_00074 from work/<candidate>/dense (images + images.txt): the black frame below
# train both with otrv recon --skip-sfm --eval, then compare:
uv run python ab_views.py work/<control> work/<candidate> out/
python flip_gif.py out/ flip.gif front_00040 back_00056 left_pillar_00072 right_repeater_00056
python front_path_plot.py coltxt front.npz front-path.png
```

**Sources.**
- LingBot-Map, Robbyant: <https://github.com/Robbyant/lingbot-map>. We used v1 (Apache-2.0) for
  inference only; no code or weights are in this repo. v2 is CC BY-NC and was not used.

---

### SIFT + LightGlue features with the global mapper (2026-11-28)

**Question.** This clip is tiny: the front camera records at 456x294 and the pillars and repeaters at
226x144. COLMAP's model behind the current splat has only 1,672 points, about 16 per image, and it
places 75 of 120 moments. Does a stronger feature pipeline give better poses, and so a sharper splat?

**Setup.** COLMAP 4.2.1, the same window, rig and match pairs. `sfm_variant.py` re-runs otrv's own
`recon.sfm` with extra feature and matching options, so everything else stays identical. Results:

| Features and matching | Mapper | Moments placed (of 120) | Points | Points per image |
|---|---|---|---|---|
| SIFT, defaults (current) | incremental | 75 | 1,672 | 16 |
| SIFT, peak threshold 0.002, 16k features, domain-size pooling, guided matching | incremental | 15 | 3,290 | 175 |
| SIFT, peak threshold 0.002 + LightGlue | incremental | 28 | 14,492 | 275 |
| ALIKED + LightGlue | incremental | 9 | 676 | 51 |
| SIFT + LightGlue | **global** | **120** | 7,416 | 77 |
| SIFT + LightGlue, frames 0-71 only | **global** | **72 of 72** | 4,788 | 82 |

More features made each image better connected. But the incremental mapper broke the scene into many
small models: it keeps the largest, so most moments were lost. The global mapper solves all
images at once and placed every moment. Refining the global model with the incremental mapper
collapsed it to 2 moments, and bundle adjustment barely changed it (reprojection error 1.25 to
1.03 px).

**Found along the way: the demo window contains a scene cut.** The global model over all 120 moments
had a jump 20 times the normal step between frames 74 and 75. All six cameras fade to black over
frames 71-74, and frame 75 is a different road: the clip joins two drives. No camera solve can connect
the two halves. That is why COLMAP's original model stops at frame 74, and why frame 74 crashed
Brush. So the scored candidate uses frames 0-71 only, one continuous scene, and its path is smooth: the
largest step is 2.4 times the median, against 29.7 in the current model.

![Front and left-pillar frames 71 to 77: the picture fades to black at frame 74, and frame 75 shows a different road with overhead traffic lights](media/experiments/sift-lightglue-global/fade-cut-frames-71-77.jpg)

![Top view of the camera paths. Left: the current model, broken into pieces with jumps. Right: SIFT + LightGlue with the global mapper on frames 0-71, smooth for all six cameras](media/experiments/sift-lightglue-global/camera-paths.png)

**Results.** Both runs used `--color-norm --steps 30000`, Brush v0.3.0 and seed 42. They were
compared on the 24 held-out views both have, at 1.33 s, 4.0 s, 6.67 s and 9.33 s:

| Camera | Current LPIPS | New LPIPS |
|---|---|---|
| front | 0.483 | **0.373** |
| left repeater | 0.382 | **0.343** |
| back | **0.417** | 0.526 |
| left pillar | **0.361** | 0.411 |
| right pillar | **0.515** | 0.545 |
| right repeater | **0.396** | 0.507 |
| **all 24** (PSNR) | **0.426** (19.13 dB) | 0.451 (18.70 dB) |

![Each held-out view flips between the real photo, the current splat and the SIFT + LightGlue splat: the front-camera intersection is much sharper with the new poses, and the back and right-repeater views are blurrier](media/experiments/sift-lightglue-global/flip.gif)

![Four held-out views (front at 4.0 s and 6.67 s, back at 1.33 s, right repeater at 4.0 s). Columns: real photo, current, SIFT + LightGlue with the global mapper](media/experiments/sift-lightglue-global/ab-grid.jpg)

Per-view scores: [`per-view-scores.json`](experiments/sift-lightglue-global/per-view-scores.json).

**Verdict: not adopted yet.** The front camera is clearly sharper:
- at 4.0 s, LPIPS improves from 0.477 to 0.240, and the traffic lights, palm trees and lane lines are crisp;
- at 6.67 s, PSNR improves from 14.8 to 18.3 dB.

But the back, pillar and right-repeater cameras got worse, so the average is worse.

**Why.**
- **Rig and intrinsics.** The global mapper refines each camera's offset on the rig and its intrinsics
  from 226x144 images. The front camera has the most texture and the most matches, so its pose is
  good, but the side cameras' rig offsets and lens models probably are not.
- **Noisier matches.** The reprojection error is 1.2 px, against 0.38 px for the current model.

**Try next:**
- the global mapper with the rig offsets and intrinsics held fixed, or copied from the current model's
  better-conditioned cameras;
- LightGlue for the front and back cameras only;
- a per-car lens calibration that is done once and reused for every clip.

**Pipeline bug to fix: scene cuts.** `otrv prep` should detect fades and cuts (the same near-black
frame in every camera, or a sudden jump in every camera at once) and keep the window on one side of
them. On this clip, the default 20 s window from 2.0 s crosses the cut. Fixed for fades in #41.

**Reproduce** (scripts in [`docs/experiments/sift-lightglue-global/`](experiments/sift-lightglue-global/)):

```sh
uv run python sfm_variant.py work/<name> work/<variant> sift_lightglue   # features + matching + otrv's mapper
ls work/<variant>/images/*/*.jpg | sed 's|.*/images/||' | awk -F'[/.]' '$2+0<72' > list.txt
colmap global_mapper --database_path work/<variant>/colmap.db --image_path work/<variant>/images \
  --output_path glob --GlobalMapper.image_list_path list.txt
# copy work/<variant> frames 0-71 to work/<cut> (meta.json: dur 12, 72 frames), then
#   recon.undistort(work/<cut>, glob/0) and recon.snapshot_dense(work/<cut>)
uv run otrv recon <cut> --skip-sfm --eval --color-norm --steps 30000 && uv run otrv bench <cut>
uv run python ../lingbot-map/ab_views.py work/<name> work/<cut> out/
FLIP_A="Current" FLIP_B="SIFT+LightGlue" python ../lingbot-map/flip_gif.py out/ flip.gif front_00024 front_00040 back_00008 right_repeater_00024
```

**Sources.**
- COLMAP: <https://colmap.github.io>. We used its global mapper (formerly GLOMAP) and its built-in
  LightGlue and ALIKED models.
- LightGlue: Lindenberger, Sarlin and Pollefeys, "LightGlue: Local Feature Matching at Light Speed",
  ICCV 2023. <https://github.com/cvg/LightGlue>

### Global mapper with the current lens and rig held fixed (2026-11-29)

**Question.** The previous entry guessed that the side and back cameras got worse because the global
mapper re-estimated their lens settings and rig offsets from tiny images. If we copy those from the
current model, where the side views look good, and freeze them, do we keep the sharper front camera
without losing the others?

**What we did.**
- Same SIFT + LightGlue database and frames 0-71 as the previous entry.
- [`fix_db.py`](experiments/frozen-lens-rig/fix_db.py) writes the current model's `cameras.txt` (OPENCV
  intrinsics) and `rigs.txt` (sensor-from-rig poses) into the database and marks the focal lengths as
  known.
- `colmap global_mapper` with `--GlobalMapper.ba_refine_focal_length 0`, `ba_refine_extra_params 0`,
  `ba_refine_principal_point 0` and `refine_sensor_from_rig 0`.
- Trained the same way (`--color-norm --steps 30000`) and scored on the same 24 held-out views.

**The solve itself is the cleanest yet:** all 72 frames placed, one smooth path for all six cameras
with no jumps, and a reprojection error of 0.53 px (1.2 px with the lens and rig free). It has fewer
points (1,221, against 4,788).

![Camera paths seen from above: the current model (left) jumps twice; the frozen lens and rig model (right) is one smooth path for all six cameras](media/experiments/frozen-lens-rig/camera-paths.png)

**Results** (mean LPIPS per camera, lower is better):

| Camera | Current | Global, lens and rig free | Global, lens and rig frozen |
|---|---|---|---|
| front | 0.483 | **0.373** | 0.424 |
| left repeater | 0.382 | **0.343** | 0.413 |
| back | **0.416** | 0.526 | 0.456 |
| left pillar | **0.361** | 0.411 | 0.391 |
| right pillar | **0.515** | 0.544 | 0.520 |
| right repeater | **0.396** | 0.508 | 0.443 |
| **all 24** (PSNR) | **0.426** (19.13 dB) | 0.451 (18.70 dB) | 0.441 (19.00 dB) |

![Held-out views flipping between the real photo, the current splat and the frozen lens and rig splat](media/experiments/frozen-lens-rig/flip.gif)

Per-view scores: [`per-view-scores.json`](experiments/frozen-lens-rig/per-view-scores.json).

**Verdict: not adopted.** Freezing the lens and rig takes back about half of the side and back loss,
but also about half of the front gain, and the current model still wins on average (it is better on
17 of 24 views).

**What we learned.**
- The lens and rig were only part of the story. Even with the current model's own cameras, a smoother
  and more consistent path does not make sharper side views.
- The current model's intrinsics are not physical either: fx and fy differ by up to 3x on the pillar
  and repeater cameras. Brush has learned to work with them, so "better" poses scored against them
  are not automatically better.
- Fewer 3D points (1,221 against 1,672) means a sparser starting point for the splat.

**Try next:** a real lens calibration per camera (one checkerboard or one long, well-registered drive)
reused for every clip, with fx = fy; then rerun both global solves on top of it.

**Reproduce** (after the previous entry's `sfm_variant.py` and `list.txt`):

```sh
cp work/<variant>/colmap.db fixed.db
python docs/experiments/frozen-lens-rig/fix_db.py fixed.db <current model as TXT>
colmap global_mapper --database_path fixed.db --image_path work/<variant>/images --output_path glob_fixed \
  --GlobalMapper.image_list_path list.txt --GlobalMapper.ba_refine_focal_length 0 \
  --GlobalMapper.ba_refine_extra_params 0 --GlobalMapper.ba_refine_principal_point 0 \
  --GlobalMapper.refine_sensor_from_rig 0
# then the same undistort, train, bench and ab_views steps as the previous entry
```

### RADIAL lens model (one focal length) (2026-11-30)

**Question.** Every model so far fitted each camera with COLMAP's `OPENCV` lens (separate fx and fy,
two radial and two tangential terms). On 226x144 frames those drift to unphysical values: fx and fy
up to 3x apart. Does a simpler lens with one focal length do better?

**First finding: the incremental mapper is luck.** Rerunning otrv's default solve on frames 0-71 gave
14 separate models and only 8 of 72 moments in the largest (48 images). The earlier "current" model
(75 moments) was a lucky run, and the original `demo` run got 4. The global mapper placed every frame
in every run, so this test uses it, and #42 now retries with it automatically.

**What we did.** Same frames 0-71, default SIFT matching, `colmap global_mapper`, one run with
`--ImageReader.camera_model OPENCV` and one with `RADIAL` ([`lens_variant.py`](experiments/radial-lens/lens_variant.py)),
both trained the same way (`--color-norm --steps 30000`) and scored on the same 24 held-out views.

| | Current (lucky incremental) | Global + OPENCV | **Global + RADIAL** |
|---|---|---|---|
| Moments placed (of 72) | 72 of the 75 | 72 | 72 |
| 3D points / observations per image | 1,672 / 16 | 528 / 4.8 | **1,502 / 14.0** |
| front LPIPS | 0.483 | 0.539 | **0.482** |
| back | 0.416 | 0.471 | **0.416** |
| left pillar | 0.361 | 0.420 | **0.353** |
| left repeater | 0.382 | 0.369 | **0.341** |
| right pillar | 0.515 | 0.577 | **0.505** |
| right repeater | **0.396** | 0.460 | 0.454 |
| **all 24** LPIPS (PSNR) | 0.426 (19.13 dB) | 0.473 (18.19 dB) | **0.425** (18.56 dB) |

![Held-out views flipping between the real photo, the current splat and the global + RADIAL splat](media/experiments/radial-lens/flip.gif)

Per-view scores: [`per-view-scores-radial.json`](experiments/radial-lens/per-view-scores-radial.json),
[`per-view-scores-opencv.json`](experiments/radial-lens/per-view-scores-opencv.json).

**Verdict: adopted** (#43, default `--camera-model RADIAL`). The lens model alone takes the global
solve from 0.473 to 0.425: as good as the best incremental run we ever got, but on every frame and
every run. PSNR is still 0.6 dB lower than the lucky run, mostly on the right repeater.

**Caveat.** One low-resolution clip. Re-check `--camera-model OPENCV` on the first full-resolution clip.

### Difix-cleaned novel views fed back into training (2026-11-30)

**Question.** Can we fill gaps by rendering the splat from new viewpoints, cleaning those renders with
NVIDIA Difix, and training on them as extra views (one round of the Difix3D+ idea)?

**What we did** ([`difix_distill.py`](experiments/difix-distill/difix_distill.py)):
- Base: the frozen-lens global model (0.441 LPIPS, entry above).
- For every third training frame (never a held-out or guard frame), move each camera 1 m left, right or
  up (in turn) and render the splat there with the C++ renderer: 120 novel views.
- Clean each with `nvidia/difix` (about 5 s per view on an M4; non-commercial research licence).
- Add them as training images with the real frame's ego mask, and mask out anything the splat never
  covered (alpha under 0.6). Retrain the same way and score on the same 24 held-out real views.

![Left: real frame. Middle: Difix-cleaned render from 1 m to the side. Right: its training mask (black = ignored)](media/experiments/difix-distill/real-vs-cleaned-novel-view.jpg)

| | Base | + cleaned views |
|---|---|---|
| LPIPS (lower is better) | 0.441 | **0.434** |
| PSNR | 19.01 dB | **19.14 dB** |
| Held-out views better | | **18 of 24**, and every camera |

![Held-out views flipping between the real photo, the base splat and the splat trained with cleaned novel views](media/experiments/difix-distill/flip.gif)

**Chase and drone views** (left base, right with cleaned views) are still streaky: the viewer's chase
camera is 7 m behind and 2.7 m above the car, far outside the 1 m shifts. The pole and sky are a
little cleaner.

![Chase (top) and drone (bottom) snapshots at 6 s, before and after](media/experiments/difix-distill/chase-drone-before-after.jpg)

Per-view scores: [`per-view-scores.json`](experiments/difix-distill/per-view-scores.json).

**Verdict: a small, consistent win; not in the pipeline yet.** Worth building as an opt-in
`otrv recon --difix-distill` (behind the same licence gate as `--enhance`), but first:
- rerun on the RADIAL model, the new best base;
- step the shifts outward over several rounds toward the chase camera's position, as Difix3D+ does,
  since that is where the gaps are;
- teach `bench` to accept the extra images (its registration gate rejects them today; the A/B above
  scores only real held-out views).

**What we learned.** Even views the splat trained on render visibly blurrier than the photos (10-22
dB PSNR against the photos before colour normalisation), so the splat is not fitting the views it
already has. Gap filling cannot fix that;
the footage resolution and camera accuracy can.
