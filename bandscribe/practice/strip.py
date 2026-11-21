"""Tab-strip videos: a play-along video with a thin tab strip under it (a few bars at a time), the bar being played
shaded pink and the sounding notes turned red - Mrs. GREEN APPLE 「Brand New」 (1qTYMfFDYE4) is the first.

``tabvid``'s reader finds nothing there: the six tab lines are a faint grey (about 240 on 255) and the frets are bold
digits without the white boxes the reader looks for, and its page logic needs the bar numbers (small red digits).
This module reads such a video on its own terms:

1. per colour frame: pink -> white, red -> black (so the shaded bar and the sounding notes read like the rest), the
   lines found on a contrast-stretched copy (``tabvid.video.tab_staves``), the bar lines by ``tabvid.staff.barlines``;
2. frets: dark blobs inside the staff band, sized like a digit, joined left to right into numbers, classified by
   ``tabvid.glyphs.classify``; the string is the nearest line, a column is the numbers within 0.6 line spacing;
3. order without bar numbers: the pink bar moves one bar to the right per bar and jumps back when the strip turns, so
   the order of shaded bars is the playing order; every other bar in a frame is numbered from the shaded one by its
   place in the strip, and the readings of one bar across frames are voted (``tabvid.video.consensus``);
4. time: a bar starts when it is first shaded; a column's time is when its notes first turn red.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

FPS = 5.0


def masks(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = rgb.astype(np.int16)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    pink = (r > 230) & (g > 190) & (b > 190) & (r - g > 8) & (r - b > 8)
    red = (r > 150) & (r - g > 70) & (r - b > 70)
    return pink, red


def gray_of(rgb: np.ndarray, pink: np.ndarray, red: np.ndarray) -> np.ndarray:
    a = rgb.astype(np.float32)
    gray = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    gray[pink] = 255.0
    gray[red] = 40.0
    return gray


def staff(gray: np.ndarray, n: int = 6) -> tuple[list[float], list[int], float] | None:
    """(line ys top to bottom, bar line xs, line spacing) of the strip's tab staff, or None."""
    from bandscribe.tabvid import staff as S
    from bandscribe.tabvid import video as V

    stretched = np.clip((gray - 215.0) * 255.0 / 37.0, 0, 255).astype(np.uint8)
    found = sorted(V.tab_staves(stretched, n), key=lambda s: -s[0][0])  # the lowest staff: the strip
    if not found:
        return None
    lines, _xs, sp = found[0]
    xs, _sp = S.barlines(stretched, lines)
    xs = close_right(list(xs), gray.shape[1])
    if len(xs) < 2:
        return None
    return [float(y) for y in lines], [int(x) for x in xs], float(sp)


def close_right(xs: list[int], width: int) -> list[int]:
    """The strip's last bar runs off the frame with no bar line after it: the frame's edge closes it when the space
    left is at least half a bar."""
    if len(xs) >= 2:
        w = float(np.median(np.diff(xs)))
        if width - 2 - xs[-1] > 0.5 * w:
            xs = xs + [int(min(width - 2, xs[-1] + w))]
    return xs


def read_bars(gray: np.ndarray, lines: list[float], xs: list[int], sp: float) -> list[dict[str, Any]]:
    """The strip's bars: {x: (left, right), cols: [[(string, text), ...]], phases: [...]}."""
    from scipy import ndimage

    from bandscribe.tabvid import glyphs as G

    y0 = int(lines[0] - 0.7 * sp)
    y1 = int(lines[-1] + 0.42 * sp)  # just under the bottom line: the stems below would join its digits
    band = np.clip((200.0 - gray[y0:y1]) / 140.0, 0.0, 1.0)
    lab, n = ndimage.label(band > 0.35)
    objs = ndimage.find_objects(lab)
    blobs = []
    for i, sl in enumerate(objs):
        if sl is None:
            continue
        h = sl[0].stop - sl[0].start
        w = sl[1].stop - sl[1].start
        if not (0.6 * sp <= h <= 1.1 * sp and 0.15 * sp <= w <= 1.6 * sp):
            continue
        if y0 + sl[0].stop < lines[0] + 0.15 * sp:  # wholly above the top line: a bar number
            continue
        crop = band[sl] * (lab[sl] == i + 1)
        blobs.append({"x0": sl[1].start, "x1": sl[1].stop, "cy": y0 + (sl[0].start + sl[0].stop) / 2.0, "crop": crop})
    blobs.sort(key=lambda b: b["x0"])
    # join digits of one number: same height, a small gap
    numbers: list[dict[str, Any]] = []
    for b in blobs:
        # the number on the same line that ends just before (another line's digit may sit between in x order)
        prev = next((nm for nm in reversed(numbers[-4:])
                     if abs(nm["cy"] - b["cy"]) < 0.3 * sp and 0 <= b["x0"] - nm["x1"] < 0.5 * sp), None)
        if prev is not None:
            prev["parts"].append(b)
            prev["x1"] = b["x1"]
        else:
            numbers.append({"x0": b["x0"], "x1": b["x1"], "cy": b["cy"], "parts": [b]})
    notes = []
    for nm in numbers:
        text = ""
        for p in nm["parts"]:
            ch, score = G.classify(p["crop"])
            if ch is not None and not (ch.isdigit() or ch == "x"):
                # on a string only a fret or an x: the 8th-rest template beats a bold 7 by a hair
                ch, score = G.classify(p["crop"], digits_only=True)
            if ch is None or score < 0.5 or not (ch.isdigit() or ch == "x"):
                text = ""
                break
            text += ch
        if not text or (text != "x" and not text.isdigit()) or (text.isdigit() and int(text) > 24):
            continue
        line = int(np.argmin([abs(nm["cy"] - y) for y in lines])) + 1
        if abs(nm["cy"] - lines[line - 1]) > 0.45 * sp:
            continue
        notes.append({"cx": (nm["x0"] + nm["x1"]) / 2.0, "line": line, "text": text})
    bars = []
    for a, b in zip(xs, xs[1:]):
        cols: list[list[dict[str, Any]]] = []
        for nt in sorted((t for t in notes if a < t["cx"] < b), key=lambda t: t["cx"]):
            if cols and abs(nt["cx"] - np.mean([c["cx"] for c in cols[-1]])) <= 0.6 * sp:
                cols[-1].append(nt)
            else:
                cols.append([nt])
        bars.append({"x": (a, b),
                     "cols": [sorted((c["line"], c["text"]) for c in col) for col in cols],
                     "phases": [round((float(np.mean([c["cx"] for c in col])) - a) / max(1, b - a), 4) for col in cols]})
    return bars


def read_frame(rgb: np.ndarray) -> dict[str, Any] | None:
    """One frame: {bars, shaded (index of the pink bar or None), red_x (x of the red notes in the staff or None)}."""
    pink, red = masks(rgb)
    gray = gray_of(rgb, pink, red)
    st = staff(gray)
    if st is None:
        return None
    lines, xs, sp = st
    bars = read_bars(gray, lines, xs, sp)
    y0, y1 = int(lines[0] - 0.5 * sp), int(lines[-1] + 0.5 * sp)
    shaded = None
    pk = pink[y0:y1].sum(0)
    if pk.max() > 0.5 * (y1 - y0):
        cover = [float(pk[a:b].mean()) for a, b in zip(xs, xs[1:])]
        k = int(np.argmax(cover))
        if cover[k] > 0.4 * (y1 - y0):
            shaded = k
    rd = red[y0:y1].sum(0)
    red_x = float(np.average(np.arange(len(rd)), weights=rd)) if rd.sum() > 20 else None
    return {"bars": bars, "shaded": shaded, "red_x": red_x, "lines": lines, "sp": sp}


def frames(video: Path, fps: float = FPS) -> Iterator[tuple[float, np.ndarray]]:
    from bandscribe.practice.cursor import _frames, _size

    w, h = _size(video)
    for i, f in enumerate(_frames(video, fps, w, h)):
        yield i / fps, f


def _layout(xs: list[int]) -> tuple[int, ...]:
    return tuple(int(round(x / 6.0)) for x in xs)


def read_video(video: Path, fps: float = FPS, read_every: int = 5,
               progress: Any = None) -> dict[str, Any]:
    """The whole video: every frame's shading and red notes, a full reading every ``read_every`` frames, then the
    playing order and the votes (module doc). Returns {bars: [{index, t, end, cols, phases, agree, votes, col_t}],
    frames, read}."""
    from bandscribe.tabvid import staff as S
    from bandscribe.tabvid import video as V

    lines_cache: tuple[list[float], float] | None = None
    g = -1                      # the global index of the shaded bar
    gmax = -1                   # the furthest bar shaded so far
    last: tuple[tuple[int, ...], int] | None = None   # (layout, first slot's bar number) of the last good frame
    base = 0                    # global index of the strip's first bar
    first_t: dict[int, float] = {}
    last_t: dict[int, float] = {}
    readings: dict[int, Counter] = {}
    phases: dict[int, dict[tuple, list[list[float]]]] = {}
    reds: dict[int, list[tuple[float, float]]] = {}
    n_frames = n_read = 0
    for i, (t, rgb) in enumerate(frames(video, fps)):
        n_frames += 1
        pink, red = masks(rgb)
        gray = gray_of(rgb, pink, red)
        if lines_cache is None:
            st = staff(gray)
            if st is None:
                continue
            lines_cache = (st[0], st[2])
        lines, sp = lines_cache
        stretched = np.clip((gray - 215.0) * 255.0 / 37.0, 0, 255).astype(np.uint8)
        xs, _ = S.barlines(stretched, lines)
        xs = close_right(list(xs), gray.shape[1])
        if len(xs) < 2:
            continue
        y0, y1 = int(lines[0] - 0.5 * sp), int(lines[-1] + 0.5 * sp)
        pk = pink[y0:y1].sum(0)
        cover = [float(pk[a:b].mean()) for a, b in zip(xs, xs[1:])]
        k = int(np.argmax(cover))
        if cover[k] < 0.4 * (y1 - y0):
            continue
        # the strip's bar numbers (consecutive): the shaded bar's number, and every slot's (a strip that slides in
        # while it turns, or keeps its last bar as its first, cannot fool a count that is not a count)
        lay = _layout(xs)
        first = slot_numbers(gray, lines, xs, sp)
        if first is None:
            if last is None or len(lay) != len(last[0]):
                continue
            first = last[1]
        last = (lay, first)
        base = first - 1            # bar numbers from 1, indexes from 0
        if gmax >= 0 and not (gmax - 1 <= base + k <= gmax + 3):
            continue                # a misread number that would jump the song: not this frame
        g = base + k
        gmax = max(gmax, g)
        t_seen = t
        first_t.setdefault(g, t_seen)
        last_t[g] = t
        rd = red[y0:y1].sum(0)
        a, b = xs[k], xs[k + 1]
        seg = rd[a:b]
        if seg.sum() > 20:
            reds.setdefault(g, []).append((t, float(np.average(np.arange(a, b), weights=seg) - a) / max(1, b - a)))
        if i % read_every == 0:
            n_read += 1
            for j, bar in enumerate(read_bars(gray, lines, xs, sp)):
                key = tuple(tuple(c) for c in bar["cols"])
                readings.setdefault(base + j, Counter())[key] += 1
                phases.setdefault(base + j, {}).setdefault(key, []).append(bar["phases"])
        if progress is not None and i % 50 == 0:
            progress(t)
    if not first_t:
        return {"bars": [], "frames": n_frames, "read": n_read}
    out = []
    n_bars = max(first_t) + 1
    starts = [first_t.get(k) for k in range(n_bars)]
    for k in range(n_bars):
        cnt = readings.get(k, Counter())
        cols = list(V.consensus(cnt)) if cnt else []
        votes = sum(cnt.values())
        agree = round(cnt.most_common(1)[0][1] / votes, 3) if votes else 0.0
        key = cnt.most_common(1)[0][0] if cnt else ()
        ph = phases.get(k, {}).get(key) or []
        ph_med = [float(np.median([p[c] for p in ph if len(p) > c])) for c in range(len(key))] if ph else []
        if len(ph_med) != len(cols):  # the voted bar has another column count than the most common reading
            same = [p for kk, pp in phases.get(k, {}).items() if len(kk) == len(cols) for p in pp]
            ph_med = [float(np.median([p[c] for p in same])) for c in range(len(cols))] if same else \
                [round((c + 0.5) / max(1, len(cols)), 4) for c in range(len(cols))]
        out.append({"index": k, "t": starts[k], "cols": [list(c) for c in cols], "phases": [round(p, 4) for p in ph_med],
                    "agree": agree, "votes": votes})
    # bar ends and the start of bars never shaded (interpolated)
    known = [(k, s) for k, s in enumerate(starts) if s is not None]
    ks = np.array([k for k, _ in known], dtype=float)
    ts = np.array([s for _, s in known], dtype=float)
    D = float(np.median(np.diff(ts) / np.diff(ks))) if len(ks) > 1 else 2.0
    half = 0.5 / fps
    for b in out:
        if b["t"] is None:
            b["t"] = float(np.interp(b["index"], ks, ts))
        b["t"] = round(max(0.0, b["t"] - half), 3)  # first seen shaded = up to one frame after it began
    # the shading and the red notes show late while a strip slides in (bar 19 at 36.3 s on a 2.0 s grid that puts
    # it at 36.1): a bar start more than 0.12 s off the line through its +-4 neighbours takes the line's value
    from bandscribe.practice.build import local_linear

    raw = [b["t"] for b in out]
    line = local_linear(raw, half=4)
    for b, r, ln in zip(out, raw, line):
        if abs(r - ln) > 0.12:
            b["t"] = round(max(0.0, ln), 3)
            b["moved"] = round(ln - r, 3)
    for j, b in enumerate(out):
        b["end"] = out[j + 1]["t"] if j + 1 < len(out) else round(b["t"] + D, 3)
    # a column's time: when its notes first turn red (red x within half the gap to its neighbours)
    for b in out:
        rs = sorted(reds.get(b["index"], []))
        ph = b["phases"]
        col_t = []
        for c, p in enumerate(ph):
            lo = (p + ph[c - 1]) / 2 if c > 0 else p - 0.06
            hi = (p + ph[c + 1]) / 2 if c + 1 < len(ph) else p + 0.06
            hit = [t for t, f in rs if lo <= f < hi]
            col_t.append(round(min(hit) - half, 3) if hit else None)
        b["col_t"] = col_t
    return {"bars": out, "frames": n_frames, "read": n_read, "bar_s": round(D, 4)}


def _col_fracs(bar: dict[str, Any]) -> list[float]:
    """Every column's place in its bar's time: from its red time where seen, else interpolated by its drawn place
    between the timed columns (or the drawn place itself, past a small left margin, with none timed)."""
    t0, t1 = bar["t"], bar["end"]
    span = max(1e-3, t1 - t0)
    ph = bar["phases"]
    known = [(p, (ct - t0) / span) for p, ct in zip(ph, bar["col_t"]) if ct is not None]
    if len(known) >= 3:  # a red time far off the line through the bar's other red times (late at a strip turn)
        xs_, ys_ = np.array([k[0] for k in known]), np.array([k[1] for k in known])
        lim = max(0.06, 0.12 / span)
        res = []
        for q in range(len(xs_)):  # each against the line through the others (a fit with it would absorb it)
            m = np.arange(len(xs_)) != q
            kk, cc = np.polyfit(xs_[m], ys_[m], 1)
            res.append(abs(ys_[q] - (kk * xs_[q] + cc)))
        q = int(np.argmax(res))
        if res[q] > lim:
            drop = round(float(xs_[q]), 4)
            bar = dict(bar)
            bar["col_t"] = [None if (ct is not None and round(float(p), 4) == drop) else ct
                            for p, ct in zip(ph, bar["col_t"])]
            known = [(p, (ct - t0) / span) for p, ct in zip(ph, bar["col_t"]) if ct is not None]
    out = []
    for p, ct in zip(ph, bar["col_t"]):
        if ct is not None:
            f = (ct - t0) / span
        elif len(known) >= 2:
            xs, ys = zip(*sorted(known))
            k, c = np.polyfit(xs, ys, 1) if not (min(xs) <= p <= max(xs)) else (None, None)
            f = float(np.interp(p, xs, ys)) if k is None else float(k * p + c)
        else:
            f = (p - 0.1) / 0.9
        out.append(round(float(min(0.999, max(0.0, f))), 4))
    for i in range(1, len(out)):  # columns keep their order
        out[i] = max(out[i], out[i - 1])
    return out


def write_read(res: dict[str, Any], vid: str, out_dir: Path, n_strings: int = 6) -> Path:
    """The reading as ``tabvid read`` files (``<vid>_n6.json`` + the sheet part ``_t1.json``) with
    ``timing: exact`` - bar starts, ends and the columns' time fractions - for ``practice.build``. An older
    ``tabvid read`` of the video is kept as ``<vid>_n6.tabvid.json``."""
    from bandscribe import atomic

    out_dir.mkdir(parents=True, exist_ok=True)
    main = out_dir / f"{vid}_n{n_strings}.json"
    if main.is_file():
        old = json.loads(main.read_text(encoding="utf-8"))
        if old.get("timing") != "exact":
            main.replace(out_dir / f"{vid}_n{n_strings}.tabvid.json")
            t1 = out_dir / f"{vid}_n{n_strings}_t1.json"
            if t1.is_file():
                t1.replace(out_dir / f"{vid}_n{n_strings}_t1.tabvid.json")
    bars = res["bars"]
    rbars = [{"number": b["index"] + 1, "t": b["t"], "cols": b["cols"], "phases": b["phases"], "agree": b["agree"],
              "frames": b["votes"]} for b in bars]
    agree = float(np.mean([b["agree"] for b in bars])) if bars else 0.0
    low = sum(b["agree"] < 0.5 for b in bars)
    verdict = "usable" if bars and low / len(bars) <= 0.2 else "doubtful"
    doc = {"format": "bandscribe.tabvid/1", "strings": n_strings, "frames": res.get("frames"), "fps": FPS,
           "timing": "exact", "reader": "practice.strip", "source": vid,
           "tracks": [{"part": 1, "bars": rbars, "notes": sum(len(c) for b in bars for c in b["cols"]),
                       "agree": round(agree, 4), "span_s": [bars[0]["t"], bars[-1]["end"]] if bars else [0, 0],
                       "end_s": bars[-1]["end"] if bars else 0.0,
                       "quality": {"verdict": verdict, "reasons": [f"판독이 갈리는 마디 {low}/{len(bars)}"]}}],
           "bars": rbars}
    sheet = {"source": f"strip:{vid}:n{n_strings}:t1", "n_strings": n_strings, "bars": []}
    for b in bars:
        fr = _col_fracs(b)
        cols = []
        for f, col in zip(fr, b["cols"]):
            notes = [{"string": int(s), "fret": None if txt == "x" else int(txt), "dead": txt == "x", "tied": False}
                     for s, txt in col]
            cols.append({"phase": f, "notes": notes})
        sheet["bars"].append({"bar": b["index"] + 1, "numerator": 4, "rest_only": not cols, "columns": cols,
                              "read": b["votes"] > 0, "agree": b["agree"]})
    atomic.write_json(main, doc)
    atomic.write_json(out_dir / f"{vid}_n{n_strings}_t1.json", sheet)
    return main


def slot_numbers(gray: np.ndarray, lines: list[float], xs: list[int], sp: float) -> int | None:
    """The bar number of the strip's first slot: each bar's number (small digits just right of its bar line,
    above the top line) read where it can be, and the strip's numbers taken as consecutive (first = the median of
    number - slot), so a misread digit does not matter. None when no number is read."""
    from scipy import ndimage

    from bandscribe.tabvid import glyphs as G

    y0, y1 = int(lines[0] - 1.4 * sp), int(lines[0] - 0.2 * sp)
    firsts = []
    for j, (a, b) in enumerate(zip(xs, xs[1:])):
        x1 = int(min(b, a + 3.0 * sp))
        reg = np.clip((200.0 - gray[y0:y1, a + 1:x1]) / 140.0, 0.0, 1.0)
        lab, n = ndimage.label(reg > 0.35)
        parts = []
        for i, sl in enumerate(ndimage.find_objects(lab)):
            h = sl[0].stop - sl[0].start
            w = sl[1].stop - sl[1].start
            if 0.3 * sp <= h <= 0.7 * sp and w <= 0.6 * sp:
                parts.append((sl[1].start, reg[sl] * (lab[sl] == i + 1)))
        if not parts:
            continue
        parts.sort(key=lambda p: p[0])
        text = ""
        for _x, crop in parts[:3]:
            ch, score = G.classify(crop, digits_only=True)
            if ch is None or score < 0.5:
                text = ""
                break
            text += ch
        if text.isdigit() and 0 < int(text) < 1000:
            firsts.append(int(text) - j)
    if not firsts:
        return None
    vals, counts = np.unique(firsts, return_counts=True)
    return int(vals[int(np.argmax(counts))])
