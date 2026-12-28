# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- **Scene layer** (`otrv scene`): photographic road / shoulder mesh, tracked vehicle shells, traffic
  lights, roadside signs, FSD-style clay overlay, sky-floater clean-up, and a per-run full-map JSON.
  The viewer loads these when present (`features.json`). See [docs/SCENE.md](docs/SCENE.md).
- **Viewer polish:** Splat / full / split / Difix toggle (Y), night mode (N), clay (G), cinematic
  fly-through camera (6), glowing turn chevrons, tap-to-go on the road, Tesla-style HUD + camera strip.
- **Full-drive map** (`otrv map`): stitch consecutive reconstructed windows into one persistent path.
- **Flicker check** (`otrv flicker`): mean / p95 frame-to-frame MAE on a PNG sequence.
- **Front vs chase compare** (`otrv compare`) and a one-shot `otrv reality` orchestrator (PROGRESS
  lines for the optional Mac drag-and-drop launcher in `tools/RealityView/`).
- `otrv clean --sky-floaters`: isolated pale hovering patches (shared with `otrv scene`).
- `prep --mask-movers` writes `detections.json` so `otrv scene` can track vehicles without a
  hand-authored detections file.

### Fixed
- Sign panels serialize as Python booleans (numpy bools aborted `otrv scene` on `json.dumps`).
- Front-camera road texture samples a dense UV grid, not just the nine ribbon vertices.
- Viewer layer (splat / clay) stays applied after the replay loop updates car/ribbon visibility.
- Tap-to-go raycasts the mesh layer; full-map toggle draws the stitched path in this run's units.
- Full-map stitch converts each window to metres before aligning, then writes a per-run copy.

High-value algorithms (Hungarian tracking, HSV lights, colour-panel signs, corridor mesh, KDTree
sky-floaters) were ported from the MIT `Spakeyvr/open-tesla-reality-view` `hw4-replay` branch into
`tsplat/scene/` so they fit this repo. Full-map stitching, fly-through, flicker and clay are
clean-room. Nothing was copied from PolyForm-licensed forks.

### Changed
- **Viewer look:** the car now sits in the reconstruction instead of looking pasted on top. New
  `viewer/look.js`:
  - an environment map captured from the splat around the car, over the clip's sky colours;
  - a world-fixed sun with a soft shadow on the road, plus contact occlusion under the body;
  - 4x MSAA, GTAO ambient occlusion and subtle bloom on lamps;
  - ACES tone mapping applied only to the meshes.

  The splat's pixels are unchanged (pixel diff 0), and `otrv render`'s overlay over its splat layer
  now matches the full frame. Glass renders tinted instead of see-through. The car's heading
  follows a smoothed spline, so turns no longer step at every keyframe. Chase and driver cams hold
  about 60 fps at 1.5x pixel ratio on an M4, and slower machines drop AO first.

## [0.2.0] - 2026-12-04

### Added
- **Multi-clip stitching (`--stitch`):** stitch consecutive TeslaCam clips into longer windows (#30).
- **GPS priors (`--gps-priors`):** feed SEI GPS telemetry into COLMAP `pose_prior_mapper` (#29).
- **Cross-platform `visloc-rs` (`gsplat_photos`) backend** (#34).
- **Coloured mesh export:** export coloured PLY/GLB mesh from cleaned splat (#33).
- **Offline viewer & CSP hardening:** vendored three.js and Spark modules with stricter CSP (#28).
- **Render & demo media:** Remotion cuts for `otrv render` and raw vs Difix docs media (#26), plus
  white-car / 2025 Model Y hero chase renders and first real-footage georeferencing results (#35, #40).
- `docs/EXPERIMENTS.md`: a log of what we tried, failures included, with stills, flip GIFs and the
  scripts for each entry (#39). `docs/HILL_CLIMB.md` now makes the write-up a step of the loop. The first
  entry tests LingBot-Map poses in place of COLMAP's, and it is not adopted: the splat is blurrier on
  the side and back cameras (LPIPS 0.513 against 0.418). The same run found a black frame
  that crashes Brush on every retry. The second entry tests SIFT + LightGlue features with COLMAP's global
  mapper: the front camera is much sharper and the side cameras are worse, so it is not adopted yet. It
  also found that the demo window contains a fade between two drives.
  The third freezes the current lens and rig in the global mapper: a clean camera path, but still
  worse on average (LPIPS 0.441 against 0.426).
  The fourth adopts a RADIAL lens model (#43). The fifth feeds Difix-cleaned novel views back into
  training: a small, consistent win (LPIPS 0.441 -> 0.434), not in the pipeline yet.

### Fixed
- `otrv prep` now notices when a window fades to black between two drives (TeslaCam clips can
  hold one), and keeps the longest stretch without the fade, moving `start` if needed (`meta.json`
  records both `requested_start` and the dropped frames under `fade`) (#41). On the demo clip the fade at
  14.3 s made COLMAP stop registering, made Brush crash on the black frame, and gave the global
  mapper a jump in the camera path.
- `otrv recon` no longer trains on a fragment of the drive when COLMAP's incremental mapper breaks
  the window into many small models (common on small, low-texture TeslaCam frames, and which piece
  wins changes from run to run). When it registers under 60% of the images, recon retries with the
  global mapper on the same matches and keeps whichever model registers more (#45). On the demo clip
  (frames 0-71): 42 of 432 images incremental, 432 of 432 after the retry.
- Sharper splats from a more realistic lens model. COLMAP now fits each camera with `RADIAL` (one
  focal length, two radial distortion terms) instead of `OPENCV`, whose separate fx/fy drifted up to
  3x apart on the 226x144 side cameras (#43). With the global mapper on the demo clip: about 3x more points per
  image and LPIPS 0.473 -> 0.425 on the held-out views. `otrv recon --camera-model OPENCV` restores
  the old behaviour.
- `otrv recon` keeps path ends in place when smoothing trajectories, fixing ~4% speed-scale bias (#36).
- `otrv bench` rejects incomplete view coverage (#37).
- `otrv render` on a fresh reconstruction stopped with "car.js is missing": it now installs the
  viewer modules, car model and `features.json` the same way `otrv view` does (#24).
- `otrv render --enhance` failed at model load after a Dependabot bump of `peft` (0.9.0 -> 0.22.0,
  which needs transformers 5.6+). The Difix pins are restored, Dependabot ignores them, and a test
  guards them (#25).
- `otrv recon` stopped at random with Brush's "IO error while loading dataset: early eof", even
  though the same dataset loads fine on the next try. It now retries that load error (up to 3
  times). Any other Brush error still stops the run straight away (#38).
- With a source-built Brush 1.x (`otrv setup-brush --from-source`), `otrv recon` trained and then
  reported "Brush exported nothing". Brush 1.x resolves a relative `--export-path` against the
  dataset's parent folder, so the splat landed in `work/<name>/work/<name>/splat`. recon now passes
  an absolute path (#38).
- Hardened native rendering, media parsing, and ingestion integrity (#27).

## [0.1.0] - 2026-11-23

First public release.

### Added
- **Pipeline:** TeslaCam ingest, frame and mask prep, rig-aware COLMAP SfM, Brush splat training
  on Metal, and a replay viewer. Supports 4- and 6-camera cars (#1).
- **Telemetry:** SEI decoder (speed, gear, steering, Autopilot, GPS) in pure Python.
- **Evaluation:** `otrv bench` scores, gates and logs every reconstruction for hill-climbing (#6).
- **Viewer v2:** drive mode, real car model support, cinematic camera, HUD, render API and an
  opt-in street map (#10, #15).
- **Studio:** a local web app to pick footage, queue builds with live progress and open results
  (#14).
- **Pipeline v2:** bench v2, post-train clean-up, transparent sky, dense depth init, colour
  normalisation, 6 fps sampling, Brush from source and a collision bake (#16).
- **Render:** `otrv render` makes cinematic MP4s, with optional NVIDIA Difix clean-up (#12).
- **C++ core:** a C++20 SEI decoder with nanobind Python bindings, checked against the Python
  decoder on fuzzed input under ASan/UBSan (#18).
- **Georeferencing:** a GPS fit gives metric scale, true north and a map origin (#19).
- `doctor`, `setup-brush` and `suggest` commands, plus friendlier CLI errors (#11).
- **Project:** an architecture and lifecycle guide ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)),
  CodeQL scanning (Python, JavaScript, C/C++), Dependabot, CODEOWNERS, and a tag-driven release
  workflow.

### Fixed
- Issues found in the first run on real footage (#9).
- Ingest ignores macOS `._*` AppleDouble files (#8).

[Unreleased]: https://github.com/jchacker5/open-tesla-reality-view/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/jchacker5/open-tesla-reality-view/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/jchacker5/open-tesla-reality-view/releases/tag/v0.1.0
