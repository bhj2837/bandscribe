"""E54 (docs/decisions.md): the guitar stem's left and right channels transcribed apart, where the guitars are apart.

E53 transcribed the stem's L and R channels as two mono views, so the transcriber hears one guitar at a time when the
guitars are panned apart (dev ANB, HBT, HNN: pooled parts 53.33 -> 63.68). This module is how ``amt_gtr`` uses it with
``amt.guitar_channels = "lr"``:

- **Gate.** Only the router windows labelled ``R3`` (different positions) take the channels' notes. Every other window
  (``R0`` one centred source, ``R1`` ADT, ``R2`` a wide same-part double, ``mixed``, ``silent``) and any time outside the
  windows keeps the mono view's notes: a channel there is the same part twice (or half of a double), so splitting by
  channel would invent a second part.
- **Collapse.** A channel's transcription can break down over a stretch (E53: ANB's right channel at 140-210 s, 30-260
  notes/s, 65-99 % shorter than 50 ms; the same kind of burst as lulu.'s bass, E46). A window falls back to mono when
  either channel there has ``>= COLLAPSE_MIN_NOTES`` notes and a share ``>= COLLAPSE_SHORT_SHARE`` shorter than
  ``SHORT_S``, or more than ``COLLAPSE_RATIO`` x the mono view's notes/s plus ``COLLAPSE_EXTRA_PER_S``. The values come
  from the dev songs ANB, HBT, HNN and 怪獣の花唄 (E53's notes): every ANB burst window trips, no window of the other
  three does.
- **Union.** In a gated window each note says where it came from (``side``): ``L``, ``R``, or ``LR`` when both channels
  have it (same pitch, onsets within ``MATCH_S``; E53's merged union). An ``LR`` note is one note in the merged guitar
  and the ``parts`` stage writes it to both parts (``shared``), as E53 scored each channel whole.

``merge`` is pure (lists of note dicts in, one list out) so G0's controls and the sheet songs run the same code.
"""

from __future__ import annotations

import bisect
from collections.abc import Mapping, Sequence
from typing import Any

MODES = ("mono", "lr")
GATE_LABELS = ("R3",)
MATCH_S = 0.05
SHORT_S = 0.05
COLLAPSE_MIN_NOTES = 20
COLLAPSE_SHORT_SHARE = 0.5
COLLAPSE_RATIO = 3.0
COLLAPSE_EXTRA_PER_S = 10.0
SIDES = ("L", "R", "LR")
FORMAT = "bandscribe.guitar_channels/1"


def _in(notes: Sequence[Mapping[str, Any]], a: float, b: float) -> list[Mapping[str, Any]]:
    return [n for n in notes if a <= float(n["onset_s"]) < b]


def collapse(ch: Sequence[Mapping[str, Any]], mono: Sequence[Mapping[str, Any]], dur_s: float) -> str | None:
    """Why a channel's notes in a window look broken down (module doc), or None."""
    n = len(ch)
    if n == 0 or dur_s <= 0:
        return None
    short = sum(1 for x in ch if float(x["offset_s"]) - float(x["onset_s"]) < SHORT_S) / n
    if n >= COLLAPSE_MIN_NOTES and short >= COLLAPSE_SHORT_SHARE:
        return f"short {short:.2f}"
    rate, mrate = n / dur_s, len(mono) / dur_s
    if rate > COLLAPSE_RATIO * mrate + COLLAPSE_EXTRA_PER_S:
        return f"dense {rate:.1f}/s vs mono {mrate:.1f}/s"
    return None


def union(left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]], tol: float = MATCH_S
          ) -> list[dict[str, Any]]:
    """L and R notes with their ``side``; a right note matching an unmatched left note (same pitch, onsets within
    ``tol``, nearest first) makes that left note ``LR`` and is dropped."""
    out = [{**n, "side": "L"} for n in left]
    by_pitch: dict[int, list[tuple[float, int]]] = {}
    for i, n in enumerate(out):
        by_pitch.setdefault(int(n["pitch"]), []).append((float(n["onset_s"]), i))
    for v in by_pitch.values():
        v.sort()
    taken: set[int] = set()
    for n in right:
        cand = by_pitch.get(int(n["pitch"])) or []
        t = float(n["onset_s"])
        k = bisect.bisect_left(cand, (t - tol, -1))
        best = None
        while k < len(cand) and cand[k][0] <= t + tol:
            i = cand[k][1]
            if i not in taken and (best is None or abs(cand[k][0] - t) < abs(out[best]["onset_s"] - t)):
                best = i
            k += 1
        if best is None:
            out.append({**n, "side": "R"})
        else:
            taken.add(best)
            out[best]["side"] = "LR"
    return out


def merge(mono: Sequence[Mapping[str, Any]], left: Sequence[Mapping[str, Any]], right: Sequence[Mapping[str, Any]],
          windows: Sequence[Mapping[str, Any]], gate_labels: Sequence[str] = GATE_LABELS
          ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(notes by onset, report): mono outside the gated windows, the channels' union inside (module doc).
    ``windows``: the router's [{start_s, end_s, label, ...}]."""
    wins = sorted(windows, key=lambda w: float(w["start_s"]))
    out: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    lr_spans: list[tuple[float, float]] = []
    for w in wins:
        a, b = float(w["start_s"]), float(w["end_s"])
        lab = w.get("label")
        row: dict[str, Any] = {"start_s": round(a, 3), "end_s": round(b, 3), "label": lab, "use": "mono"}
        if lab in gate_labels:
            m, ln, rn = _in(mono, a, b), _in(left, a, b), _in(right, a, b)
            why = {s: r for s, r in (("L", collapse(ln, m, b - a)), ("R", collapse(rn, m, b - a))) if r}
            if why:
                row.update(use="mono", collapse=why)
            else:
                row["use"] = "lr"
                lr_spans.append((a, b))
                out.extend(union(ln, rn))
        rows.append(row)

    def in_lr(t: float) -> bool:
        k = bisect.bisect_right(lr_spans, (t, float("inf"))) - 1
        return k >= 0 and lr_spans[k][0] <= t < lr_spans[k][1]

    out.extend(dict(n) for n in mono if not in_lr(float(n["onset_s"])))
    out.sort(key=lambda n: (float(n["onset_s"]), int(n["pitch"]), float(n["offset_s"]), n.get("instrument") or "",
                            str(n.get("side", ""))))  # the NoteSet order
    sides = {s: sum(1 for n in out if n.get("side") == s) for s in SIDES}
    report = {"format": FORMAT, "mode": "lr", "gate_labels": list(gate_labels), "windows": rows,
              "lr_windows": sum(1 for r in rows if r["use"] == "lr"),
              "gated_windows": sum(1 for r in rows if r["label"] in gate_labels),
              "collapsed_windows": sum(1 for r in rows if r.get("collapse")),
              "lr_s": round(sum(b - a for a, b in lr_spans), 3),
              "notes": {"mono_in": len(mono), "left_in": len(left), "right_in": len(right), "out": len(out),
                        "mono_kept": sum(1 for n in out if "side" not in n), **sides}}
    return out, report


SIDE_ILD_DB = 6.0  # parts: a channel note's ILD as the diarizer sees it (|ILD| >= 3 dB is already one side, E51)


def side_sigs(notes: Sequence[Mapping[str, Any]], sigs: Sequence[Mapping[str, Any]], veto_db: float = 0.0
              ) -> list[dict[str, Any]]:
    """The stereo signatures the diarizer sees: an ``L`` / ``R`` note is on its channel's side, whatever the stem's
    ILD at its harmonics says (the channel heard it alone); ``LR`` and mono notes keep their measured signature.
    E55 ``veto_db`` > 0: a channel's note whose measured ILD puts it on the other side by at least that much keeps its
    measured signature (the other guitar's bleed into this channel)."""
    out = []
    for n, s in zip(notes, sigs):
        side = n.get("side")
        ild = (s or {}).get("ild_db")
        if side in ("L", "R") and veto_db > 0 and ild is not None and (
                float(ild) <= -veto_db if side == "L" else float(ild) >= veto_db):
            out.append(dict(s or {}))
        elif side in ("L", "R"):
            mag = SIDE_ILD_DB if ild is None else max(SIDE_ILD_DB, abs(float(ild)))
            out.append({**(s or {}), "ild_db": mag if side == "L" else -mag, "coh": 1.0})
        else:
            out.append(dict(s or {}))
    return out
