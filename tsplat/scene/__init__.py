"""Optional post-recon scene layer: road mesh, tracked vehicles, lights, signs, full map.

`otrv scene <name>` writes viewer JSON/PNG the replay page loads when present. Missing files
are skipped; existing ingest/prep/recon/view commands are unchanged.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import actors, clay, fullmap, road, signals, signs


@dataclass
class Options:
    road: bool = True
    vehicles: bool = True
    lights: bool = True
    signs: bool = True
    clay: bool = True
    floaters: bool = True
    fullmap: bool = True
    detections: Path | None = None
    half_width_m: float = 3.7
    shoulder_m: float = 1.8


def run(work: Path, opts: Options | None = None) -> dict:
    """Build optional viewer assets next to scene.ply / path.json. Returns a summary dict."""
    opts = opts or Options()
    vd = work / "viewer"
    path = json.loads((vd / "path.json").read_text())
    summary: dict = {"name": work.name, "wrote": []}
    if opts.floaters:
        from .. import clean

        src = vd / "scene_raw.ply"
        if not src.exists():
            src = vd / "scene.ply"
        if src.exists():
            rargs = json.loads((work / "recon_args.json").read_text()) if (work / "recon_args.json").exists() else {}
            rules = clean.Rules(**{**rargs.get("clean", {}), "sky_floaters": True})
            clean.run(work, src, rules)
            summary["wrote"].append("scene.ply")
            summary["floaters"] = True
    if opts.road:
        summary["road"] = road.write(work, path, half_width_m=opts.half_width_m, shoulder_m=opts.shoulder_m)
        summary["wrote"].append("road.json")
    if opts.vehicles:
        summary["actors"] = actors.write(work, path, detections=opts.detections)
        if summary["actors"]["tracks"]:
            summary["wrote"].append("actors.json")
    if opts.lights:
        summary["lights"] = signals.write(work, path)
        if summary["lights"]["heads"]:
            summary["wrote"].append("lights.json")
    if opts.signs:
        summary["signs"] = signs.write(work, path)
        if summary["signs"]["signs"]:
            summary["wrote"].append("signs.json")
    if opts.clay:
        summary["clay"] = clay.write(work, path, summary)
        summary["wrote"].append("clay.json")
    if opts.fullmap:
        summary["fullmap"] = fullmap.stitch([work], vd / "fullmap.json")
        summary["wrote"].append("fullmap.json")
    (vd / "scene_layer.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "name"}, indent=1))
    print(f"scene: wrote {', '.join(summary['wrote']) or 'nothing'} in {vd}")
    return summary


def stitch_maps(works: list[Path], out: Path) -> dict:
    """Merge consecutive reconstructed windows into one persistent map (viewer/fullmap.json)."""
    return fullmap.stitch(works, out)
