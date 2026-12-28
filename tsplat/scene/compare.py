"""Side-by-side front-camera vs 3D chase compare.

Pairs each rendered chase frame with the nearest prepared front-camera still (or a
source MP4 when --video and --front are given). Speed and a shared timecode sit under both.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZE = (2560, 1080)
PANEL = (1256, 814)


def font(px: int, *, bold: bool = False):
    for name in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default()


def panel(im: Image.Image) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    tw, th = PANEL
    scale = max(tw / w, th / h)
    nw, nh = int(w * scale), int(h * scale)
    im = im.resize((nw, nh), Image.BILINEAR)
    x, y = (nw - tw) // 2, (nh - th) // 2
    return im.crop((x, y, x + tw, y + th))


def layout(seconds: float):
    outer = Image.new("RGB", SIZE, "#101318")
    ink = ImageDraw.Draw(outer)
    title, small, speed, counter = font(46, bold=True), font(30), font(57, bold=True), font(32)
    for x, label, source in [(20, "Front camera", "recorded"), (1284, "3D replay", "chase camera")]:
        ink.text((x + 15, 60), label, fill="#f3f5f6", font=title, anchor="lm")
        ink.text((x + PANEL[0] - 15, 60), source, fill="#abb4c1", font=small, anchor="rm")
    ink.rounded_rectangle((350, 1001, 1990, 1009), 4, fill="#36404c")
    ink.text((165, 1007), "km/h", fill="#bcc7d4", font=small, anchor="lm")

    def draw(a: Image.Image, b: Image.Image, t: float, metres_per_s: float) -> np.ndarray:
        result = outer.copy()
        ink = ImageDraw.Draw(result)
        ink.text((142, 1004), str(round(metres_per_s * 3.6)), fill="white", font=speed, anchor="rm")
        ink.text((2518, 1006), f"{t:05.2f}  /  {seconds:05.2f} s", fill="#d8e0ec", font=counter, anchor="rm")
        x = 350 + round(1640 * t / max(seconds, 1e-6))
        ink.rounded_rectangle((350, 1001, x, 1009), 4, fill="#5093ff")
        ink.ellipse((x - 9, 996, x + 9, 1014), fill="#d3e6ff")
        rgb = np.array(result)
        rgb[118 : 118 + PANEL[1], 20 : 20 + PANEL[0]] = np.asarray(panel(a))
        rgb[118 : 118 + PANEL[1], 1284 : 1284 + PANEL[0]] = np.asarray(panel(b))
        return rgb

    return draw


def nearest_front(work: Path, t: float) -> Path | None:
    images = sorted((work / "images" / "front").glob("*.jpg"))
    if not images:
        return None
    meta = json.loads((work / "meta.json").read_text()) if (work / "meta.json").exists() else {}
    fps = float(meta.get("fps") or 6)
    i = int(np.clip(round(t * fps), 0, len(images) - 1))
    return images[i]


def compare(
    work: Path, chase_frames: list[Path], out: Path, fps: float = 30.0, telemetry: list[dict] | None = None
) -> Path:
    """Write a compare PNG sequence (or a single PNG if one frame) from stills. MP4 via ffmpeg if available."""
    if not chase_frames:
        raise ValueError("compare needs at least one chase frame")
    seconds = (len(chase_frames) - 1) / fps if len(chase_frames) > 1 else 1.0
    draw = layout(max(seconds, 1e-3))
    tel = telemetry
    if tel is None and (work / "viewer" / "telemetry.json").exists():
        tel = json.loads((work / "viewer" / "telemetry.json").read_text())
    tel = tel or []

    def speed_at(t: float) -> float:
        if not tel:
            return 0.0
        i = min(range(len(tel)), key=lambda k: abs(tel[k]["t"] - t))
        return float(tel[i].get("mph") or 0) / 2.23694

    frames = []
    for i, chase in enumerate(chase_frames):
        t = i / fps
        front = nearest_front(work, t)
        a = Image.open(front) if front else Image.new("RGB", PANEL, "#222")
        b = Image.open(chase)
        frames.append(draw(a, b, t, speed_at(t)))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".png" or len(frames) == 1:
        Image.fromarray(frames[0]).save(out.with_suffix(".png") if out.suffix.lower() != ".png" else out)
        return out
    from ..render import encode

    encode(frames, out, fps, SIZE)
    return out
