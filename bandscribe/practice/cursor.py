"""Bar times from a tab video's own playback cursor (Guitar Pro style: the bar being played is shaded yellow, a thin
blue line moves through it).

The page times of ``tabvid.video.bar_times`` (when a page first shows, bars spread evenly) were a beat or more off on
青春コンプレックス, starting with bar 1 (it begins 0.3 s *before* the video does; the page anchor put it at 0). The
cursor is the video's own clock, so where a video has one it gives every bar's start directly:

1. frames are read in colour from the video (ffmpeg pipe, ``FPS`` per second);
2. in each frame the yellow shading's widest run of columns is the current bar ``[x0, x1]`` and the bluest column
   inside it the cursor ``xc``; ``f = (xc - x0) / (x1 - x0)``;
3. ``f`` grows through a bar and drops back at the next one (a page scroll moves shading and cursor together, so it
   does not touch ``f``): every drop of more than ``DROP`` is a new bar;
4. a bar's start = the first frame in it minus its ``f`` (mapped through the drawn bar's margins, see
   ``build.phase_pads``) times the median bar length, averaged with the last frame of the bar before plus what it had
   left.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

FPS = 5.0
DROP = 0.3


def _frames(video: Path, fps: float, width: int, height: int):
    from bandscribe.ingest.decode import tool_path

    cmd = [tool_path("ffmpeg"), "-loglevel", "error", "-i", str(video), "-vf", f"fps={fps}", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 7)
    size = width * height * 3
    try:
        while True:
            buf = p.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, dtype=np.uint8).reshape(height, width, 3)
    finally:
        p.stdout.close()
        p.kill()


def _size(video: Path) -> tuple[int, int]:
    from bandscribe.ingest.decode import tool_path

    out = subprocess.run([tool_path("ffprobe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height", "-of", "csv=p=0", str(video)], capture_output=True, text=True,
                         timeout=60, check=True).stdout.strip().splitlines()[0]
    w, h = out.split(",")[:2]
    return int(w), int(h)


def frame_sample(rgb: np.ndarray) -> tuple[int, int, int] | None:
    """(x0, x1, xc) of the shaded bar and the cursor in one frame, or None."""
    a = rgb.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    yel = (r > 225) & (g > 225) & (b > 140) & (b < 228) & (r - b > 18)
    rows = np.nonzero(yel.sum(1) > 40)[0]
    if len(rows) < 20:
        return None
    # the score panel: the longest run of shaded rows (a yellowish patch in the playing video above is not it)
    runs, start, prev = [], rows[0], rows[0]
    for y in rows[1:]:
        if y - prev > 6:
            runs.append((start, prev))
            start = y
        prev = y
    runs.append((start, prev))
    y0, y1 = max(runs, key=lambda q: q[1] - q[0])
    if y1 - y0 < 20:
        return None
    col = yel[y0:y1 + 1].sum(0)
    on = col > 0.35 * (y1 - y0 + 1)
    if on.sum() < 15:
        return None
    # the widest run of shaded columns (the cursor line interrupts it: bridge gaps of a few columns)
    idx = np.nonzero(on)[0]
    runs, start, prev = [], idx[0], idx[0]
    for x in idx[1:]:
        if x - prev > 12:  # the cursor line (about 7 px) splits the shading
            runs.append((start, prev))
            start = x
        prev = x
    runs.append((start, prev))
    x0, x1 = max(runs, key=lambda q: q[1] - q[0])
    if x1 - x0 < 15:
        return None
    # the thin blue line, blended with the yellow shading, reads light cyan: red drops, green stays ((216, 233, 212)
    # against the shading's (245, 246, 212))
    line = (g - r > 8) & (r < 238) & (g > 190) & (b > 150)
    bc = line[y0:y1 + 1, x0:x1 + 1].sum(0).astype(float)
    bc[:3] = 0  # the bar line and the shading's edge are not the cursor
    bc[-3:] = 0
    if bc.max() < 0.12 * (y1 - y0 + 1) or bc.max() < 3 * (np.median(bc) + 1):
        return None
    xc = x0 + int(np.argmax(bc))
    return int(x0), int(x1), int(xc)


def track(video: Path, fps: float = FPS) -> list[tuple[float, int, int, int]]:
    """(time s, x0, x1, xc) for every frame where the shading and the cursor were found."""
    w, h = _size(video)
    out = []
    for i, frame in enumerate(_frames(video, fps, w, h)):
        s = frame_sample(frame)
        if s is not None:
            out.append((round(i / fps, 3), *s))
    return out


def bar_index(samples: Sequence[Sequence[float]], drop: float = DROP) -> np.ndarray:
    """The bar (from 0) each sample is in: a new bar where the cursor's in-bar fraction drops by more than ``drop``."""
    f = np.array([(s[3] - s[1]) / max(1, s[2] - s[1]) for s in samples], dtype=float)
    bar = np.zeros(len(f), dtype=int)
    for i in range(1, len(f)):
        bar[i] = bar[i - 1] + (1 if f[i] < f[i - 1] - drop else 0)
    return bar


def column_time(phase: float, curve: Sequence[tuple[float, float]]) -> float | None:
    """The time (s) the cursor passes the drawn place ``phase`` of a bar, from that bar's (fraction, time) samples:
    interpolated inside, a straight line through them outside (the first column of a line's first bar sits right of
    a wide clef margin, before the first sample). None with fewer than two samples."""
    pts = sorted(curve)
    if len(pts) < 2:
        return None
    f = np.array([p[0] for p in pts]); t = np.array([p[1] for p in pts])
    if f[-1] - f[0] < 0.05:
        return None
    if f[0] <= phase <= f[-1]:
        return float(np.interp(phase, f, t))
    k, c = np.polyfit(f, t, 1)
    return float(k * phase + c)


def bar_curves(samples: Sequence[Sequence[float]], drop: float = DROP) -> dict[int, list[tuple[float, float]]]:
    """Per bar (from 0): the cursor's (drawn fraction, time) samples."""
    bar = bar_index(samples, drop)
    out: dict[int, list[tuple[float, float]]] = {}
    for b, s in zip(bar, samples):
        out.setdefault(int(b), []).append(((s[3] - s[1]) / max(1, s[2] - s[1]), float(s[0])))
    return out


def bar_starts(samples: Sequence[Sequence[float]], n_bars: int, pads: tuple[float, float] = (0.0, 0.0),
               drop: float = DROP) -> tuple[list[float] | None, dict[str, Any]]:
    """Every bar's start (video s) and the end of the last, from ``track``'s samples; None (with why) when the
    number of bars the cursor went through is not ``n_bars`` (give or take one at the ends)."""
    if len(samples) < 10:
        return None, {"why": "cursor not found", "samples": len(samples)}
    left, right = pads
    span = max(0.2, 1.0 - left - right)
    t = np.array([s[0] for s in samples], dtype=float)
    f = np.array([(s[3] - s[1]) / max(1, s[2] - s[1]) for s in samples], dtype=float)
    u = np.clip((f - left) / span, 0.0, 1.0)  # drawn fraction -> time fraction
    bar = bar_index(samples, drop)
    seen = int(bar[-1]) + 1
    info = {"samples": len(samples), "bars_seen": seen, "bars": n_bars}
    if abs(seen - n_bars) > 1:
        info["why"] = f"cursor went through {seen} bars, the tab has {n_bars}"
        return None, info
    # a bar line is crossed between the last frame of one bar and the first of the next: split that gap by what the
    # first had left and the second had done (bars' middles are not used - the drawn spacing is not exactly the
    # rhythm's, and the first bar of a line has a wider margin for the clef)
    groups: dict[int, list[int]] = {}
    for i in range(len(t)):
        groups.setdefault(int(bar[i]), []).append(i)
    bounds = {}
    for k in sorted(groups):
        if k - 1 not in groups:
            continue
        a, b = groups[k - 1][-1], groups[k][0]
        left_a, done_b = 1.0 - u[a], u[b]
        w = left_a + done_b
        bounds[k] = float(t[a] + (t[b] - t[a]) * (left_a / w if w > 0.02 else 0.5))
    ks = sorted(bounds)
    if len(ks) < 2:
        info["why"] = "too few bar changes"
        return None, info
    D = float(np.median(np.diff([bounds[k] for k in ks])))
    out = np.full(n_bars, np.nan)
    for k, v in bounds.items():
        if k < n_bars:
            out[k] = v
    if 0 in groups and 1 in bounds:
        out[0] = bounds[1] - D
    idx = np.nonzero(np.isfinite(out))[0]
    out = np.interp(np.arange(n_bars), idx, out[idx])
    last = groups.get(n_bars - 1)
    end = float(t[last[-1]] + (1.0 - u[last[-1]]) * D) if last else float(out[-1] + D)
    res = [float(x) for x in np.maximum.accumulate(out)] + [float(max(end, out[-1] + 0.05))]
    info["bar_s"] = round(D, 4)
    info["bar_changes"] = len(ks)
    return res, info
