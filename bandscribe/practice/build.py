"""A practice song from a tab-video read (``bandscribe practice add``).

One tab, two sounds. The score's bar lines carry ``\\sync`` points on the *video* timeline (+ the video's lead-in
pad), so alphaTab follows the video's sound as it is. The record plays on its own timeline; the page converts its
time to video time through ``map`` before it moves the cursor, so switching the sound never rewrites the score.
Every sound gets silence in front (its ``pad``) so the tab's first note comes at ``LEAD_IN_S`` on all of them, and
an empty bar fills that lead-in (docs/TAB_VIDEO.md 6).

Package ``data/practice/<id>/``: ``meta.json``, ``score.alphatex`` and ``cursor.json`` (the cursor samples). The
sounds stay where they are (``data/eval/tabvid/audio/``, the job's ``input/``); ``meta.json`` names them.

- **Bar times, best first:** (1) the video's own playback cursor (``practice.cursor``: a Guitar Pro style shading
  and cursor line) - bar starts and every column's time inside its bar; (2) without one, the page times
  straightened, one lead (chroma coarse, onsets fine) and, with the record's job, our bar lines
  (``snap_to_bar_lines``). Onsets alone pick a bar or three off in a repeating strum.
- **Rhythm:** a column's time inside its bar snaps to 16ths (``GRID``), written without ties (``_untied``; rests fill
  the gap). Good enough to read and follow; it is not the video's notation.
- **Map (video s -> record s):** ``precise_map`` from the two sounds' onsets (the video's sound is the record: a steady
  offset, here 0.30 s); the DTW path (``smooth_map``) only when the onsets do not agree.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bandscribe import paths

FORMAT = "bandscribe.practice/1"
GRID = 12                      # ticks: a 16th at notation.TPB = 48 per quarter
LEAD_RANGE_S = 3.0
FINE_S = 0.15
LEAD_IN_S = 2.0                # every sound starts this long before the tab's first note
STANDARD = {6: [40, 45, 50, 55, 59, 64], 4: [28, 33, 38, 43], 5: [23, 28, 33, 38, 43], 7: [35, 40, 45, 50, 55, 59, 64]}
NAMES = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
         "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}


class PracticeError(Exception):
    """A practice song that cannot be built (Korean message for the user)."""


def root() -> Path:
    return paths.DATA / "practice"


def song_id(read: Path, track: int) -> str:
    return f"{read.stem}_t{track}"


def parse_tuning(text: str | None, n_strings: int) -> list[int]:
    """Open-string pitches, lowest string first: "E A D G B E" (octaves guessed upward from the standard lowest
    string), "E2 A2 D3 G3 B3 E4", or a semitone shift of the standard tuning ("-1" = half a step down)."""
    std = STANDARD.get(n_strings)
    if std is None:
        raise PracticeError(f"{n_strings}줄 악기의 기본 튜닝을 모릅니다. --tuning 으로 적어 주세요.")
    if not text:
        return list(std)
    t = text.strip()
    if re.fullmatch(r"[+-]?\d+", t):
        return [p + int(t) for p in std]
    toks = t.replace(",", " ").split()
    if len(toks) != n_strings:
        raise PracticeError(f"튜닝이 {n_strings}줄이 아닙니다: {text!r}")
    out: list[int] = []
    for i, tok in enumerate(toks):
        m = re.fullmatch(r"([A-Ga-g][#bB]?)(-?\d)?", tok)
        if not m:
            raise PracticeError(f"튜닝을 읽지 못했습니다: {tok!r}")
        pc = NAMES[m.group(1).upper()]
        if m.group(2) is not None:
            p = 12 * (int(m.group(2)) + 1) + pc
        else:  # the octave nearest the standard string, above the previous string
            ref = std[i]
            p = min((12 * o + pc for o in range(0, 9)), key=lambda q: abs(q - ref))
            if out and p <= out[-1]:
                p += 12
        out.append(p)
    return out


# --------------------------------------------------------------------------------------------- bar times


def bar_times(sheet_bars: Sequence[Mapping[str, Any]], read_bars: Sequence[Mapping[str, Any]]) -> list[float]:
    """Start (video s) of every bar of the sheet, plus the end of the last: the read's ``t`` by bar number; bars the
    read has no time for are interpolated by position (extrapolated with the median bar length at the ends)."""
    known = {int(b["number"]): float(b["t"]) for b in read_bars if b.get("t") is not None}
    idx = np.arange(len(sheet_bars), dtype=float)
    have = [(i, known[int(b["bar"])]) for i, b in enumerate(sheet_bars) if int(b["bar"]) in known]
    if len(have) < 2:
        raise PracticeError("마디 시각이 두 개 미만이라 소리에 맞출 수 없습니다.")
    xi = np.array([h[0] for h in have], dtype=float)
    ti = np.maximum.accumulate(np.array([h[1] for h in have], dtype=float))
    step = float(np.median(np.diff(ti) / np.diff(xi))) if len(have) > 1 else 2.0
    t = np.interp(idx, xi, ti)
    t[idx < xi[0]] = ti[0] - (xi[0] - idx[idx < xi[0]]) * step
    t[idx > xi[-1]] = ti[-1] + (idx[idx > xi[-1]] - xi[-1]) * step
    t = np.maximum.accumulate(t)
    end = t[-1] + step
    return [round(float(x), 3) for x in t] + [round(float(end), 3)]


def phase_pads(sheet_bars: Sequence[Mapping[str, Any]]) -> tuple[float, float]:
    """(left, right) margins of a bar in the read's phases. A column's phase is its x between the bar lines, and a
    tab draws a margin before the first beat and gives the last beat its own width: on 青春コンプレックス 8 even 8ths
    sit at 0.15 ... 0.89. Measured on full bars (at least two columns a beat, mostly even values): left = the median
    first column, right = what is left after the last column and one median step. Read as time without this, the
    first beat lands an 8th late and the rest are squeezed."""
    firsts, rights = [], []
    for b in sheet_bars:
        ph = [float(c["phase"]) for c in b.get("columns", [])]
        num = max(1, int(b.get("numerator") or 4))
        if len(ph) >= 2 * num:
            step = float(np.median(np.diff(ph)))
            firsts.append(ph[0])
            rights.append(1.0 - (ph[-1] + step))
    if len(firsts) < 3:
        return 0.0, 0.0
    left = float(np.clip(np.median(firsts), 0.0, 0.3))
    right = float(np.clip(np.median(rights), 0.0, 0.2))
    return round(left, 4), round(right, 4)


def unpad(sheet_bars: Sequence[Mapping[str, Any]], pads: tuple[float, float]) -> list[dict[str, Any]]:
    """The bars with every phase mapped from the drawn bar to time inside the bar: (phase - left) / (1 - left -
    right), clipped to [0, 1)."""
    left, right = pads
    span = max(0.2, 1.0 - left - right)
    out = []
    for b in sheet_bars:
        nb = dict(b)
        nb["columns"] = [{**c, "phase": float(min(0.999, max(0.0, (float(c["phase"]) - left) / span)))}
                         for c in b.get("columns", [])]
        out.append(nb)
    return out


def column_times(sheet_bars: Sequence[Mapping[str, Any]], times: Sequence[float]) -> list[float]:
    """Video time of every column that sounds (a note that is not tied or dead)."""
    out = []
    for i, b in enumerate(sheet_bars):
        a, e = times[i], times[i + 1]
        for c in b.get("columns", []):
            if any(not n.get("tied") and not n.get("dead") for n in c.get("notes", [])):
                out.append(a + float(c["phase"]) * (e - a))
    return out


def onset_env(y: np.ndarray, sr: int, hop: int = 512) -> tuple[np.ndarray, float]:
    """The sound's onset strength, standardised, and its frame rate."""
    import librosa

    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    return (env - env.mean()) / (env.std() + 1e-9), sr / hop


def best_lag(times: Sequence[float], env: np.ndarray, fps: float, max_s: float) -> tuple[float, float]:
    """(lag s, prominence): the shift of ``times`` that lands them on the strongest onsets (positive = the sound is
    later). Prominence = the best mean onset strength over the median absolute one across the lags tried."""
    n = len(env)
    lags = np.arange(-int(max_s * fps), int(max_s * fps) + 1)
    idx = np.round(np.asarray(times, dtype=float) * fps).astype(int)
    scores = []
    for lag in lags:
        j = idx + lag
        j = j[(j >= 0) & (j < n)]
        scores.append(float(env[j].mean()) if len(j) else -np.inf)
    sc = np.array(scores)
    if not np.isfinite(sc).any():
        return 0.0, 0.0
    k = int(np.argmax(sc))
    prom = float(sc[k] / (np.median(np.abs(sc[np.isfinite(sc)])) + 1e-9))
    return round(float(lags[k] / fps), 3), round(prom, 2)


def local_linear(times: Sequence[float], half: int = 6) -> list[float]:
    """Each bar time replaced by a straight line fitted through its +-``half`` neighbours: the page anchors come in
    0.5 s steps (2 frames/s) and a page's bars are spread evenly between them, so the raw times jump at page turns;
    the tempo itself changes slowly."""
    t = np.asarray(times, dtype=float)
    n = len(t)
    out = np.empty(n)
    for i in range(n):
        a, b = max(0, i - half), min(n, i + half + 1)
        x = np.arange(a, b, dtype=float)
        k, c = np.polyfit(x, t[a:b], 1) if b - a >= 3 else (0.0, t[i])
        out[i] = k * i + c
    out = np.maximum.accumulate(out)
    return [float(v) for v in out]


def chroma_frames(y: np.ndarray, sr: int, hop: int = 1024) -> tuple[np.ndarray, float]:
    """The sound's chroma (12 x frames), each frame scaled to unit length, and its frame rate."""
    import librosa

    c = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
    return c / (np.linalg.norm(c, axis=0, keepdims=True) + 1e-9), sr / hop


def chroma_lag(sheet_bars: Sequence[Mapping[str, Any]], times: Sequence[float], tuning: Sequence[int],
               to_audio: Any, chroma: np.ndarray, fps: float, max_s: float = 4.0) -> tuple[float, float]:
    """(lag s, separation): the shift of the tab that best matches its pitch classes with the sound's chroma. The
    harmony tells bars apart where onsets cannot (a strum pattern repeats every bar, so onsets fit equally well a bar
    or three off). Separation = the best score over the best one at least ``0.4`` s away."""
    n_str = len(tuning)
    events = []  # (start s, end s, pitch classes) on the sound's timeline
    for i, b in enumerate(sheet_bars):
        a, e = times[i], times[i + 1]
        cols = b.get("columns", [])
        for j, c in enumerate(cols):
            pcs = sorted({(tuning[n_str - int(n["string"])] + int(n["fret"] or 0)) % 12 for n in c.get("notes", [])
                          if not n.get("dead") and 1 <= int(n["string"]) <= n_str})
            if not pcs:
                continue
            s = a + float(c["phase"]) * (e - a)
            nxt = a + float(cols[j + 1]["phase"]) * (e - a) if j + 1 < len(cols) else e
            events.append((to_audio(s), to_audio(min(nxt, s + (e - a) / 2)), pcs))
    if len(events) < 8:
        return 0.0, 0.0
    T = chroma.shape[1]
    cum = np.concatenate([np.zeros((12, 1)), np.cumsum(chroma, axis=1)], axis=1)
    s_f = np.array([ev[0] for ev in events]) * fps
    e_f = np.array([ev[1] for ev in events]) * fps
    pcmask = np.zeros((len(events), 12))
    for k, ev in enumerate(events):
        pcmask[k, ev[2]] = 1.0 / len(ev[2])
    lags = np.arange(-int(max_s * fps), int(max_s * fps) + 1)
    scores = np.full(len(lags), -np.inf)
    for li, lag in enumerate(lags):
        a = np.clip(np.round(s_f + lag).astype(int), 0, T)
        b = np.clip(np.maximum(np.round(e_f + lag).astype(int), a + 1), 0, T)
        ok = b > a
        if ok.sum() < 8:
            continue
        seg = (cum[:, b[ok]] - cum[:, a[ok]]) / (b[ok] - a[ok])  # 12 x events: mean chroma over each note
        scores[li] = float(np.mean(np.sum(seg.T * pcmask[ok], axis=1)))
    k = int(np.argmax(scores))
    far = np.abs(lags - lags[k]) > 0.4 * fps
    second = float(np.max(scores[far])) if far.any() else 0.0
    return round(float(lags[k] / fps), 3), round(float(scores[k] / (second + 1e-9)), 3)


def snap_to_bar_lines(tab_s: Sequence[float], lines_s: Sequence[float], *, skip_cost: float = 0.4,
                      max_err: float = 0.65) -> tuple[list[float] | None, dict[str, Any]]:
    """The tab's bar starts (song s, from the page times) paired in order with our bar lines (the job's grid) by a
    dynamic programme (match cost = time gap, a tab bar or a line left out costs ``skip_cost``), and each paired bar
    moved onto its line; bars left out keep their place relative to their paired neighbours. Page times come in 0.5 s
    steps and drift up to half a bar; our bar lines are beat-tracked. None (with the reason) when the pairing is poor:
    under 60 % of the tab paired within ``max_err``, or a median gap over 0.3 s."""
    t, g = np.asarray(tab_s, dtype=float), np.asarray(lines_s, dtype=float)
    n, m = len(t), len(g)
    if n < 4 or m < 4:
        return None, {"why": "too few bars"}
    D = np.full((n + 1, m + 1), np.inf)
    D[0, :] = np.arange(m + 1) * skip_cost
    D[:, 0] = np.arange(n + 1) * skip_cost
    move = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0 match, 1 skip tab bar, 2 skip line
    for i in range(1, n + 1):
        cost = np.abs(t[i - 1] - g)
        cost[cost > max_err] = np.inf
        for j in range(1, m + 1):
            best, mv = D[i - 1, j - 1] + cost[j - 1], 0
            if D[i - 1, j] + skip_cost < best:
                best, mv = D[i - 1, j] + skip_cost, 1
            if D[i, j - 1] + skip_cost < best:
                best, mv = D[i, j - 1] + skip_cost, 2
            D[i, j], move[i, j] = best, mv
    pairs = {}
    i, j = n, m
    while i > 0 and j > 0:
        mv = move[i, j]
        if mv == 0:
            pairs[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif mv == 1:
            i -= 1
        else:
            j -= 1
    gaps = np.array([abs(t[a] - g[b]) for a, b in pairs.items()])
    info = {"paired": len(pairs), "bars": n, "median_gap_s": round(float(np.median(gaps)), 3) if len(gaps) else None}
    if len(pairs) < 0.6 * n or not len(gaps) or np.median(gaps) > 0.3:
        info["why"] = "poor pairing"
        return None, info
    idx = np.array(sorted(pairs))
    moved = t.copy()
    moved[idx] = g[[pairs[a] for a in idx]]
    shift = np.interp(np.arange(n), idx, moved[idx] - t[idx])  # left-out bars move with their neighbours
    out = t + shift
    out[idx] = moved[idx]
    return [float(x) for x in np.maximum.accumulate(out)], info


def lin_interp(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """``np.interp`` inside, slope 1 outside (a bar past the aligned span keeps the sound's pace) - as the page does."""
    if x <= xs[0]:
        return float(ys[0] + (x - xs[0]))
    if x >= xs[-1]:
        return float(ys[-1] + (x - xs[-1]))
    return float(np.interp(x, xs, ys))


def _xcorr(seg: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Correlation of ``seg`` (standardised) with every position of ``ref`` (one value per start, FFT)."""
    n = len(ref) + len(seg)
    c = np.fft.irfft(np.fft.rfft(ref, n) * np.conj(np.fft.rfft(seg, n)), n)
    return c[:len(ref) - len(seg) + 1] / len(seg)


def precise_map(v_env: np.ndarray, s_env: np.ndarray, fps: float, *, window_s: float = 6.0, step_s: float = 3.0,
                local_s: float = 0.5, switch_margin: float = 0.15, min_corr: float = 0.35) -> tuple[list[list[float]], dict]:
    """Video s -> song s from the two sounds' onset envelopes (standardised, ``fps`` frames/s), for a video whose sound
    is the record (a cover over the backing track, a playthrough): far finer than the DTW path, which runs on smoothed
    chroma at 5 frames/s and wobbled by +-0.6 s, and once jumped 9 s on 青春コンプレックス's intro where the true offset
    was a steady 0.30 s.
    1. one offset for the whole video (full cross-correlation);
    2. per ``window_s`` window (every ``step_s``): the best offset within +-``local_s`` of the current one; the current
       offset changes only when three windows in a row find, anywhere in the song, a better match (by
       ``switch_margin``) at one new offset - a cut or an added section. A repeated chorus matches well elsewhere in a
       single window, so one window alone never moves it;
    3. offsets median-filtered over five windows; both axes kept rising."""
    W, step, loc = int(window_s * fps), max(1, int(step_s * fps)), int(local_s * fps)
    if len(v_env) < W or len(s_env) < W:
        raise PracticeError("소리가 너무 짧아 원곡과 맞출 수 없습니다.")
    full = _xcorr(v_env, s_env) if len(s_env) >= len(v_env) else None
    if full is not None:
        off0 = int(np.argmax(full))
    else:
        off0 = -int(np.argmax(_xcorr(s_env, v_env)))
    rows = []  # (window start, local best offset, local corr, full best offset, full corr)
    cur = off0
    pending: list[int] = []
    for a in range(0, len(v_env) - W + 1, step):
        seg = v_env[a:a + W]
        if seg.std() < 0.3:
            continue
        seg = (seg - seg.mean()) / (seg.std() + 1e-9)
        c = _xcorr(seg, s_env)
        lo, hi = max(0, a + cur - loc), min(len(c) - 1, a + cur + loc)
        if lo > hi:
            continue
        k_loc = lo + int(np.argmax(c[lo:hi + 1]))
        k_full = int(np.argmax(c))
        c_loc, c_full = float(c[k_loc]), float(c[k_full])
        if c_full > c_loc + switch_margin and abs((k_full - a) - cur) > loc:
            pending.append(k_full - a)
            if len(pending) >= 3 and max(pending[-3:]) - min(pending[-3:]) <= int(0.15 * fps):
                cur = int(np.median(pending[-3:]))
                pending = []
                lo, hi = max(0, a + cur - loc), min(len(c) - 1, a + cur + loc)
                k_loc = lo + int(np.argmax(c[lo:hi + 1]))
                c_loc = float(c[k_loc])
        else:
            pending = []
        rows.append((a, k_loc - a, c_loc))
    good = [(a, off) for a, off, cc in rows if cc >= min_corr]
    if len(good) < 2:
        raise PracticeError("영상 소리와 원곡이 같은 녹음이 아닌 것 같습니다(어택이 맞지 않음).")
    offs = np.array([g[1] for g in good], dtype=float)
    sm = np.array([np.median(offs[max(0, i - 2):i + 3]) for i in range(len(offs))])
    v = np.array([(g[0] + W / 2) / fps for g in good])
    s = v + sm / fps
    for i in range(1, len(v)):
        v[i] = max(v[i], v[i - 1] + 0.001)
        s[i] = max(s[i], s[i - 1] + 0.001)
    info = {"offset_s": round(off0 / fps, 3), "windows": len(rows), "windows_used": len(good),
            "offset_range_s": [round(float(sm.min() / fps), 3), round(float(sm.max() / fps), 3)]}
    return [[round(float(a), 3), round(float(b), 3)] for a, b in zip(v, s)], info


def smooth_map(path: Sequence[Sequence[float]], window: int = 9) -> list[list[float]]:
    """The DTW path (video s, song s) with the offset median-filtered over ``window`` points and both axes kept
    rising (strictly, by a millisecond, so the page can invert it)."""
    if len(path) < 2:
        raise PracticeError("원곡과 맞춘 경로가 너무 짧습니다.")
    v = np.array([p[0] for p in path], dtype=float)
    s = np.array([p[1] for p in path], dtype=float)
    off = s - v
    h = window // 2
    sm = np.array([np.median(off[max(0, i - h):i + h + 1]) for i in range(len(off))])
    s2 = v + sm
    for i in range(1, len(s2)):
        s2[i] = max(s2[i], s2[i - 1] + 0.001)
        v[i] = max(v[i], v[i - 1] + 0.001)
    return [[round(float(a), 3), round(float(b), 3)] for a, b in zip(v, s2)]


# --------------------------------------------------------------------------------------------- the score


def _untied(tick: int, gap: int, tpb: int = 48) -> int:
    """How long a column is written: the longest value that needs no tie from where it starts (the read has no note
    lengths, and a chord held to the next column fills a tab with tied "(5)" copies). On a beat: whole beats up to
    the gap (``spell_bar`` merges them on strong beats), else an 8th or a 16th; on the half beat an 8th; on a 16th a
    16th. The rest of the gap is a rest."""
    r = tick % tpb
    if r == 0:
        if gap >= tpb:
            return (gap // tpb) * tpb
        return tpb // 2 if gap >= tpb // 2 else GRID
    if r == tpb // 2:
        return tpb // 2 if gap >= tpb // 2 else GRID
    return GRID


def score_tex(title: str, sheet_bars: Sequence[Mapping[str, Any]], times: Sequence[float], tuning: Sequence[int],
              *, name: str = "Guitar", artist: str | None = None, lead_in: bool = False) -> str:
    """alphaTex of the tab: one fretted track, bars synced to ``times`` (the score's s). With ``lead_in`` an empty
    bar from 0 to the first bar comes first (somewhere to click to hear the start, and the lead-in's count)."""
    if lead_in:
        sheet_bars = [{"bar": 0, "numerator": int(sheet_bars[0].get("numerator") or 4), "columns": []}] + list(sheet_bars)
        times = [0.0] + list(times)
    from bandscribe.tab import alphatex as AT
    from bandscribe.tab import notation as N

    n_str = len(tuning)
    bars: list[Any] = []
    events: list[tuple[int, int, list[Any]]] = []
    g = 0
    for i, b in enumerate(sheet_bars):
        num = max(1, int(b.get("numerator") or 4))
        bar = N.WBar(bar=int(b["bar"]), start_gtick=g, n_beats=num, beat_unit="quarter", numerator=num,
                     denominator=4, start_s=float(times[i]), feel=None)
        bars.append(bar)
        length = num * N.TPB
        by_tick: dict[int, list[Any]] = {}
        for c in b.get("columns", []):
            tick = int(round(float(c["phase"]) * length / GRID)) * GRID
            tick = min(max(tick, 0), length - GRID)
            for n in c.get("notes", []):
                s = int(n["string"])
                if not 1 <= s <= n_str:
                    continue
                fret = int(n["fret"]) if n.get("fret") is not None else 0
                pitch = tuning[n_str - s] + fret
                fx = ("x",) if n.get("dead") else ()
                notes = by_tick.setdefault(tick, [])
                if all(o.string != s for o in notes):
                    notes.append(N.WNote(pitch=pitch, string=s, fret=fret, tie=bool(n.get("tied")), fx=fx))
        ticks = sorted(by_tick)
        for j, tick in enumerate(ticks):
            gap = (ticks[j + 1] if j + 1 < len(ticks) else length) - tick
            events.append((g + tick, _untied(tick, gap), sorted(by_tick[tick], key=lambda x: x.string)))
        g += length
    beats = N.spell_track(events, bars, {})
    tempi = AT.written_tempi(bars)
    tr = AT.WTrack(name=name, short=name[:4], instrument="electricguitarclean", fretted=True, tuning=list(tuning),
                   capo=0, beats=beats)
    return AT.write(AT.WScore(title=title, bars=bars, tempo_qpm=tempi, tracks=[tr], artist=artist))


# --------------------------------------------------------------------------------------------- package


def _cursor_times(video_file: Path, cache: Path, n_bars: int, pads: tuple[float, float]):
    """Bar times from the video's playback cursor (``practice.cursor``), the samples cached next to the song."""
    import json

    from bandscribe import atomic
    from bandscribe.practice import cursor as C

    samples = None
    if cache.is_file():
        try:
            have = json.loads(cache.read_text(encoding="utf-8"))
            if have.get("video") == video_file.name and have.get("size") == video_file.stat().st_size:
                samples = have["samples"]
        except (OSError, ValueError, KeyError):
            samples = None
    if samples is None:
        samples = [list(s) for s in C.track(video_file)]
        cache.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(cache, {"video": video_file.name, "size": video_file.stat().st_size, "fps": C.FPS,
                                  "samples": samples})
    times, info = C.bar_starts(samples, n_bars, pads)
    return times, info, samples


def _now() -> str:
    from datetime import datetime

    return datetime.now().isoformat(timespec="seconds")


def build(read: Path, track: int, *, video_audio: Path | None, song_audio: Path | None, alignment: dict | None,
          tuning: Sequence[int] | None = None, title: str = "", job: str | None = None,
          dest_root: Path | None = None, video_file: Path | None = None) -> dict[str, Any]:
    """Write ``<dest_root>/<id>/{meta.json, score.alphatex}``; returns the meta."""
    import json

    from bandscribe import atomic

    doc = json.loads(read.read_text(encoding="utf-8"))
    n_str = int(doc.get("strings") or 6)
    sheet_path = read.with_name(f"{read.stem}_t{track}.json")
    if not sheet_path.is_file():
        raise PracticeError(f"트랙 {track} 의 탭이 없습니다: {sheet_path.name}")
    sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
    tracks = doc.get("tracks") or []
    if not 1 <= track <= len(tracks):
        raise PracticeError(f"트랙 {track} 이 없습니다 (이 영상은 {len(tracks)}트랙).")
    tinfo = tracks[track - 1]
    # a reading that already timed every bar and column (``practice.strip``: the phases are fractions of the bar's time)
    exact = doc.get("timing") == "exact"
    pads = (0.0, 0.0) if exact else phase_pads(sheet["bars"])
    out_cache = (dest_root or root()) / song_id(read, track) / "cursor.json"
    sbars = unpad(sheet["bars"], pads)
    times = bar_times(sbars, tinfo["bars"])
    tun = list(tuning) if tuning else STANDARD.get(n_str) or STANDARD[6]

    from bandscribe.tabvid import align as A

    sources: dict[str, Any] = {}
    video_y = A.load(video_audio) if video_audio is not None else None
    video_dur = round(len(video_y) / A.SR, 3) if video_y is not None else times[-1]
    if video_audio is not None:
        sources["video"] = {"label": "영상 원음", "file": str(video_audio), "duration": video_dur}
    song_y = A.load(song_audio) if song_audio is not None else None
    song_map, map_info = None, None
    if song_y is not None:
        if video_y is not None:
            ve, fps = onset_env(video_y, A.SR, hop=256)
            se, _ = onset_env(song_y, A.SR, hop=256)
            try:
                song_map, map_info = precise_map(ve, se, fps)
                map_info["by"] = "onset"
            except PracticeError:
                song_map = None
        if song_map is None and alignment and alignment.get("path"):
            song_map, map_info = smooth_map(alignment["path"]), {"by": "dtw"}
        if song_map is not None:
            sources["song"] = {"label": "원곡", "file": str(song_audio), "job": job,
                               "verdict": (alignment or {}).get("verdict"), "similarity": (alignment or {}).get("similarity")}
    if not sources:
        raise PracticeError("들을 소리가 없습니다 (영상 소리도 원곡도 없음).")

    # bar times: the page times (bars spread evenly over each page), straightened over +-8 bars (the page anchors come
    # in 0.5 s steps), then one lead for the whole video - coarse from the pitches (chroma: bars are told apart, which
    # onsets cannot do in a repeating strum), fine from the onsets within +-FINE_S (less than half an 8th at 190 bpm)
    cursor_times, cursor_info = None, None
    if exact:
        cursor_times = [float(b["t"]) for b in tinfo["bars"]] + [float(tinfo.get("end_s") or tinfo["bars"][-1]["t"] + 2.0)]
        cursor_info = {"by": "strip", "bars_seen": len(sbars), "samples": doc.get("frames"),
                       "bar_s": round(float(np.median(np.diff(cursor_times))), 4)}
    elif video_file is not None:
        cursor_times, cursor_info, samples = _cursor_times(video_file, out_cache, len(sbars), pads)
        if cursor_times is not None:
            # every column's place in its bar from when the cursor passed it (the drawn spacing is not the rhythm's,
            # and a line's first bar has the clef and time signature in front: one margin for all put bar 1's first
            # chord of 青春コンプレックス three 16ths late)
            from bandscribe.practice import cursor as C

            curves = C.bar_curves(samples)
            redone = 0
            # bar 1 has no bar before it: its start was the next bar line minus a bar. A first column within the
            # first 16th (and a little) is its downbeat (青春コンプレックス: 0.08 s after that guess, written as a 16th rest)
            if 0 in curves and sheet["bars"] and sheet["bars"][0].get("columns"):
                t_first = C.column_time(float(sheet["bars"][0]["columns"][0]["phase"]), curves[0])
                a0, a1 = cursor_times[0], cursor_times[1]
                if t_first is not None and a0 < t_first < a0 + (a1 - a0) / 16 + 0.04:
                    cursor_times[0] = t_first
                    cursor_info["bar1_from_first_note"] = round(t_first - a0, 3)
            for k, (rb, b) in enumerate(zip(sheet["bars"], sbars)):
                a0, a1 = cursor_times[k], cursor_times[k + 1]
                if a1 <= a0 or k not in curves:
                    continue
                cols = []
                for rc, c in zip(rb.get("columns", []), b.get("columns", [])):
                    tc = C.column_time(float(rc["phase"]), curves[k])
                    if tc is None:
                        cols = None
                        break
                    cols.append({**c, "phase": float(min(0.999, max(0.0, (tc - a0) / (a1 - a0))))})
                if cols is not None:
                    b["columns"] = cols
                    redone += 1
            cursor_info["columns_from_cursor"] = redone
    times = local_linear(times, half=8)
    if song_map is not None:
        V = [p[0] for p in song_map]
        S = [p[1] for p in song_map]
        ref_y, to_audio, ref = song_y, (lambda x: lin_interp(x, V, S)), "song"
    else:
        ref_y, to_audio, ref = video_y, (lambda x: x), "video"
    info: dict[str, Any] = {"ref": ref, "map": map_info, "pads": list(pads)}
    if cursor_times is None and cursor_info is not None:
        info["cursor"] = cursor_info
    if cursor_times is not None:
        lead_total = 0.0
        info.update(lead_s=0.0, cursor=cursor_info)
    elif ref_y is not None:
        ch, cfps = chroma_frames(ref_y, A.SR)
        coarse, sep = chroma_lag(sbars, times, tun, to_audio, ch, cfps, max_s=LEAD_RANGE_S)
        env, efps = onset_env(ref_y, A.SR)
        shifted = [t + coarse for t in times]
        fine, prom = best_lag([to_audio(c) for c in column_times(sbars, shifted)], env, efps, FINE_S)
        lead_total = round(coarse + (fine if prom >= 2.0 else 0.0), 3)
        info.update(coarse_s=coarse, coarse_sep=sep, fine_s=fine, fine_prom=prom, lead_s=lead_total)
    else:
        lead_total = 0.0
        info.update(lead_s=0.0)
    times = list(cursor_times) if cursor_times is not None else [t + lead_total for t in times]

    # with the record's job: every bar onto our bar lines (beat-tracked), paired in order
    if song_map is not None and job and cursor_times is None:
        try:
            from bandscribe.eval import sheets as E

            o = E.ours(Path(paths.JOBS) / job)
            lines = sorted(float(o.tempo.beat_to_time(b)) for b in o.bar_starts)
            beat_len = float(np.median(np.diff([float(o.tempo.beat_to_time(b)) for b in range(min(o.n_beats, 400))])))
            song_t = [lin_interp(x, V, S) for x in times]
            snapped, sinfo = snap_to_bar_lines(song_t[:-1], lines)
            if snapped is not None:
                last_len = (lines[lines.index(snapped[-1]) + 1] - snapped[-1]) if snapped[-1] in lines and \
                    lines.index(snapped[-1]) + 1 < len(lines) else (song_t[-1] - song_t[-2])
                song_new = snapped + [snapped[-1] + last_len]
                times = [lin_interp(x, S, V) for x in song_new]
                sinfo["beat_s"] = round(beat_len, 4)
            info["bar_lines"] = sinfo
        except Exception as e:  # noqa: BLE001 - no grid in the job: the page times stay
            info["bar_lines"] = {"why": f"no grid: {e}"[:120]}
    # the cursor also tells a bar's length: a bar a beat or more off the usual one gets its own beat count (tabvid
    # reads no time signatures - 青春コンプレックス bar 116 is a 2/4 bar read as 4/4)
    if cursor_times is not None:
        dur = np.diff(np.asarray(times, dtype=float))
        D = float(np.median(dur))
        changed = []
        for k, b in enumerate(sbars):
            num = max(1, int(b.get("numerator") or 4))
            q = num * dur[k] / D
            if abs(q - num) > 0.7 and 1 <= round(q) <= 8:
                b["numerator"] = int(round(q))
                changed.append([int(b["bar"]), int(round(q))])
        if changed:
            info["meter_from_cursor"] = changed
    # the same lead-in for every sound (owner: "the silence before the music differs between the two"): the page puts
    # silence in front of each sound so the tab's first note comes at LEAD_IN_S on all of them (the video's sound had
    # its first chord at 0.12 s, the record at 0.46 s - no time to get ready, and nothing before bar 1 to click). The
    # score's axis is the video's time + the video's pad; an empty bar before bar 1 fills the lead-in.
    cols = column_times(sbars, times)
    first_v = cols[0] if cols else times[0]
    for sid_, src in sources.items():
        first = first_v if sid_ == "video" else lin_interp(first_v, [p[0] for p in song_map], [p[1] for p in song_map])
        src["pad"] = round(max(0.0, LEAD_IN_S - first), 3)
    score_offset = round(max(0.0, LEAD_IN_S - first_v), 3)
    times = [round(t + score_offset, 3) for t in times]
    for k in range(1, len(times)):
        times[k] = max(times[k], round(times[k - 1] + 0.001, 3))
    lead_s, lead_conf = lead_total, info.get("coarse_sep", 0.0)

    sid = song_id(read, track)
    out_dir = (dest_root or root()) / sid
    tex = score_tex(title or sid, sbars, times, tun, name=f"Guitar {track}" if n_str >= 6 else f"Bass {track}",
                    lead_in=times[0] > 0.3)
    meta = {
        "format": FORMAT, "id": sid, "title": title or sid, "video": read.name.rsplit("_n", 1)[0], "track": track,
        "built": _now(),  # the page keys its saved sync nudges by this: a rebuilt song starts from 0 again
        "strings": n_str, "tuning": tun, "bars": len(sbars), "bar_times": times, "score_offset": score_offset,
        "video_duration": video_dur,
        "lead_s": lead_s, "lead_conf": lead_conf, "timing": info,
        "quality": (tinfo.get("quality") or {}).get("verdict"),
        "sources": sources, "map": song_map, "read": read.name,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic.write_text(out_dir / "score.alphatex", tex)
    atomic.write_json(out_dir / "meta.json", meta)
    return meta


def list_songs(base: Path | None = None) -> list[dict[str, Any]]:
    import json

    d = base or root()
    out = []
    for m in sorted(d.glob("*/meta.json")) if d.is_dir() else []:
        try:
            meta = json.loads(m.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta.get("format") == FORMAT:
            out.append(meta)
    return out
