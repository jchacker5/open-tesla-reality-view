# Scene layer: road, actors, lights, signs, clay, full map

Optional post-recon assets that the replay viewer loads when present. Existing `ingest` / `prep` /
`recon` / `view` commands are unchanged.

```sh
uv run otrv recon drive1          # as before
uv run otrv scene drive1          # writes viewer/*.json + road.png
uv run otrv view drive1           # the page picks them up via features.json
```

`otrv reality drive1 --skip-recon --no-view` is the same scene step plus `PROGRESS` lines for the
Mac launcher (`tools/RealityView/`).

## What is written

| File | Source | Viewer |
|---|---|---|
| `viewer/road.json` + `road.png` | Path corridor coloured from the front camera (fallback: splat + painted lanes) | Photographic road / shoulder mesh |
| `viewer/actors.json` | YOLO boxes persisted as `detections.json` by `prep --mask-movers`, associated with IoU + Hungarian matching | Textured vehicle box shells |
| `viewer/lights.json` | HSV blobs stacked as red / amber / green in the front camera | Traffic-light heads |
| `viewer/signs.json` + `signs/*.png` | Colour panels in the front camera | Roadside sign planes |
| `viewer/clay.json` | Lane polylines, crosswalk stripes, splat-cluster building slabs | FSD-style clay overlay (G) |
| `viewer/fullmap.json` | This window, or `otrv map a b c` across consecutive runs | Persistent full-drive path |

Sky-floater isolation (`--sky-floaters` on `clean`, on by default in `scene`) drops isolated pale
patches hovering near the road. It lives in `tsplat/clean.py` so `otrv clean` and `otrv scene` share
one implementation.

## Viewer controls

| Control | Action |
|---|---|
| `Y` / **full** | Cycle **splat / full / split / Difix** (Difix needs `viewer/difix.mp4` from `otrv render --enhance`) |
| `N` / **night** | Night mode (darker lighting, glowing chevrons and lamps) |
| `G` / **clay** | Clay overlay: hide the splat, show lane paint, crosswalks, buildings, vehicles |
| `6` / **fly** | Cinematic fly-through along the corridor (high, looking down-forward) |
| Click the road | Tap-to-go: seek the car to that point |
| **full map** | Draw the stitched persistent path in this run's scene units (`otrv map` on consecutive windows) |

The left camera strip and telemetry HUD are the Tesla-style overlay; `C` still hides the cameras.

## Other commands

```sh
uv run otrv map drive1 drive2     # stitch consecutive windows
uv run otrv flicker drive1        # MAE / p95 / flicker index on render PNGs
uv run otrv compare drive1        # front camera vs chase stills (needs `otrv render --keep-frames`)
uv run otrv clean drive1 --sky-floaters
```

Algorithms were ported from the MIT `Spakeyvr/open-tesla-reality-view` `hw4-replay` branch (Hungarian
tracking, HSV lights, colour-panel signs, corridor mesh, KDTree sky-floaters) into `tsplat/scene/`
so they fit this repo's file data contract. Full-map stitching, drone fly-through, the flicker
metric and clay overlay are clean-room. Nothing was copied from PolyForm-licensed forks.

## Follow-ups that need a Mac

- Compile `tools/RealityView/` (`build.sh` needs Swift + the macOS SDK).
- Judge sky-floater and dehaze thresholds on real daylight footage.
- Confirm Spark + the road mesh composite at 60 fps on Apple silicon.
