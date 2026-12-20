"""Part diarizer stages (M7a; ``bandscribe.pipeline.graph`` owns names and deps):

- ``notesig`` (CPU, seconds): ``notesig.json`` - the stereo signature (``bandscribe.router.notesig``: ILD, coherence,
  mid/side at the note's own harmonics) of every guitar note of the notes stage, in ``guitar_all.json`` order, read
  from the ``sep`` stage's stereo guitar stem. A stage of its own so that another part count (``--parts``) does not
  redo it.
- ``parts`` (CPU, well under a second): ``guitar_lines.json`` - the notes stage's guitar notes, each with its Line
  (``line`` = "1".."4" in Part view order, "u" = Unassigned), the Line's posterior ``p`` and the ``amber`` flag
  (DESIGN 4.2: 0.4-0.6), ``rep`` (M7b: the notes it repeats in the repeat map's matched bars, which an edit of
  its part follows), and the Part view itself: the part count (estimate, two hypotheses, forced, reasons) and
  the Lines with their names (``bandscribe.parts.diarize``; with ``[parts] track`` the M7b tracker re-decides
  whole windows first). Windows and their labels come from the ``router`` stage, bars from ``grid``, the repeat
  map from ``sections``. ``tab.guitar_parts`` = N (``run --parts N``) forces N Lines. ``quant`` reads the guitar
  notes from here; ``tab`` / ``score`` write one fretted track per Line next to the merged reference staff and an
  Unassigned staff.
"""

from __future__ import annotations

import bisect
import logging
from pathlib import Path
from typing import Any

from bandscribe import atomic
from bandscribe.amt import channels as CH

log = logging.getLogger(__name__)

NOTESIG_FILE = "notesig.json"
NOTESIG_FORMAT = "bandscribe.notesig/1"
LINES_FILE = "guitar_lines.json"
LINES_FORMAT = "bandscribe.guitar_lines/2"
UNASSIGNED = "u"


class PartsStageError(RuntimeError):
    """User-facing (Korean) problem of a parts stage."""


def _cfg(cfg: Any) -> Any:
    from bandscribe.config import Config

    return cfg if isinstance(cfg, Config) else Config.model_validate(cfg or {})


def _channels_on(cfg: Any) -> bool:
    return str(_cfg(cfg).amt.guitar_channels) == "lr"


def notesig_params(cfg: Any) -> dict[str, Any]:
    from bandscribe.router import notesig as NS

    out = {"n_fft": NS.N_FFT, "hop": NS.HOP, "hold_s": NS.HOLD_S, "low_hz": NS.LOW_HZ, "n_harm": NS.N_HARM}
    if _channels_on(cfg):  # E55: also the count notes' signatures (default key unchanged)
        out["count_notes"] = "mono"
    return out


COUNT_FILE = "guitar_count.json"  # bandscribe.amt.stage.COUNT_FILE


def count_inputs(notes_dir: Path, notesig_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """E55: (the mono pass's notes, their signatures) when the run transcribed the channels, else None."""
    p = Path(notes_dir) / COUNT_FILE
    sig = atomic.read_json(Path(notesig_dir) / NOTESIG_FILE)
    if not p.is_file() or "count_sigs" not in sig:
        return None
    return list(atomic.read_json(p).get("notes") or []), list(sig.get("count_sigs") or [])


def run_notesig(ctx: Any) -> None:
    from bandscribe.router import notesig as NS
    from bandscribe.router.stage import _read_stereo

    dep = {k: Path(v) for k, v in ctx.dep_dirs.items()}
    notes = list(atomic.read_json(dep["notes"] / "guitar_all.json").get("notes") or [])
    x, sr = _read_stereo(dep["sep"] / "stems" / "guitar.wav")
    sigs = NS.signatures(x, sr, notes) if notes else []
    doc = {"format": NOTESIG_FORMAT, "params": dict(ctx.params), "n_notes": len(notes), "sigs": sigs}
    cpath = dep["notes"] / COUNT_FILE
    if ctx.params.get("count_notes") == "mono" and cpath.is_file():  # E55
        cnotes = list(atomic.read_json(cpath).get("notes") or [])
        doc["count_sigs"] = NS.signatures(x, sr, cnotes) if cnotes else []
    atomic.write_json(Path(ctx.out_dir) / NOTESIG_FILE, doc)


def parts_params(cfg: Any) -> dict[str, Any]:
    """``[parts]`` + ``tab.guitar_parts`` (0 = estimate, N = force N Lines)."""
    c = _cfg(cfg)
    p = c.parts
    out = {"k": int(c.tab.guitar_parts),
           "count": {"n_min": int(p.n_min), "min_windows": int(p.min_windows), "min_sections": int(p.min_sections),
                     "side_db": float(p.side_db), "use_class": bool(p.use_class),
                     "use_symbolic": bool(p.use_symbolic), "use_width": bool(p.use_width),
                     "width_ms_hi": float(p.width_ms_hi), "width_coh_hi": float(p.width_coh_hi),
                     "width_ms_lo": float(p.width_ms_lo), "width_n_min": int(p.width_n_min)},
           "tau": float(p.tau), "track": bool(p.track)}
    if p.note_side_db > 0:  # E51: written only when on, so a stage without it keeps its key
        out["count"].update(note_side_db=float(p.note_side_db), note_side_coh=float(p.note_side_coh))
    if _channels_on(c):  # E55: count on the mono pass's notes when the channels were transcribed
        out["count_from"] = "mono"
        if p.channel_veto_db > 0:
            out["channel_veto_db"] = float(p.channel_veto_db)
    return out


def bar_index(notes: list[dict[str, Any]], bars: list[dict[str, Any]]) -> list[int]:
    """The grid bar each note starts in (the nearest one outside the grid)."""
    if not bars:
        return [int(float(n["onset_s"]) // 2.0) for n in notes]
    starts = [float(b["start_s"]) for b in bars]
    out = []
    for n in notes:
        k = max(0, bisect.bisect_right(starts, float(n["onset_s"])) - 1)
        out.append(int(bars[k]["bar"]))
    return out


def parts_song(notes: list[dict[str, Any]], sigs: list[dict[str, Any]], windows: list[dict[str, Any]],
               bars: list[dict[str, Any]], params: dict[str, Any], repeat: dict[str, Any] | None = None,
               count: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = None) -> dict[str, Any]:
    """The ``guitar_lines.json`` body (module doc)."""
    from bandscribe.parts import diarize as DZ
    from bandscribe.parts import track as TR

    if len(sigs) != len(notes):
        raise PartsStageError(f"음표별 스테레오 서명 수({len(sigs)})가 기타 음 수({len(notes)})와 다릅니다(버그)")
    k = int(params.get("k") or 0)
    run = dict(bar_of=bar_index(notes, bars), params=params.get("count"), tau=float(params.get("tau", 0.4)),
               tracking={} if params.get("track") else None, repeat=repeat)
    sided = any(n.get("side") in ("L", "R") for n in notes)
    veto = float(params.get("channel_veto_db") or 0.0)
    if sided and count is not None and not k:
        # E55: the part count comes from the mono pass (``count`` = its notes and signatures, what the run without the
        # channels counts on); the channels' notes are then assigned with that count forced
        cn, cs = count
        dc = DZ.diarize(cn, cs, windows, bar_of=bar_index(cn, bars), params=params.get("count"), tau=run["tau"])
        kk = int(dc["count"]["chosen"]) or 1
        d = DZ.diarize(notes, CH.side_sigs(notes, sigs, veto) if kk >= 2 else sigs, windows, k_force=kk, **run)
        d = {**d, "count": {**dc["count"], "chosen": d["count"]["chosen"], "forced": None, "channels": kk >= 2,
                            "count_from": "mono", "reasons": list(dc["count"].get("reasons") or [])}}
    else:
        d = DZ.diarize(notes, sigs, windows, k_force=k or None, **run)
    if sided and (count is None or k) and d["count"]["chosen"] >= 2:
        # E54 (bandscribe.amt.channels): the part count stays the measured signatures' (a wide double's channels are
        # one part: its notes sit near 0 dB ILD); once there are parts, a note one channel heard alone is on that
        # channel's side, and a note both heard is in both parts (``shared`` below)
        ds = DZ.diarize(notes, CH.side_sigs(notes, sigs, veto), windows, k_force=k or d["count"]["chosen"], **run)
        d = {**ds, "count": {**d["count"], "chosen": ds["count"]["chosen"],
                             "reasons": list(d["count"].get("reasons") or []) + [
                                 r for r in ds["count"].get("reasons") or [] if r not in (d["count"].get("reasons") or [])],
                             "channels": True}}
    rep = TR.repeat_links(notes, bars, repeat)
    out_notes = []
    split = len(d["lines"]) >= 2
    for n, s, nl, rp in zip(notes, sigs, d["note"], rep):
        shared = bool(split and nl["line"] is not None and n.get("side") == "LR")
        out_notes.append({**n, "line": UNASSIGNED if nl["line"] is None else str(nl["line"]), "p": nl["p"],
                          "amber": bool(nl["amber"]), "shared": shared, "ild_db": s.get("ild_db"), "rep": rp})
    lines = [{k_: ln[k_] for k_ in ("number", "name", "short", "role", "cls", "position", "notes", "bars", "key",
                                    "kind")} for ln in d["lines"]]
    return {"count": d["count"], "lines": lines, "windows": d["windows"], "notes": out_notes,
            "unassigned": sum(1 for n in out_notes if n["line"] == UNASSIGNED)}


def run_parts(ctx: Any) -> None:
    dep = {k: Path(v) for k, v in ctx.dep_dirs.items()}
    gdoc = atomic.read_json(dep["notes"] / "guitar_all.json")
    notes = list(gdoc.get("notes") or [])
    sigs = list(atomic.read_json(dep["notesig"] / NOTESIG_FILE).get("sigs") or [])
    windows = list(atomic.read_json(dep["router"] / "router.json").get("windows") or [])
    bars = list(atomic.read_json(dep["grid"] / "grid.json").get("bars") or [])
    rpath = dep["sections"] / "repeat_map.json" if "sections" in dep else None
    repeat = atomic.read_json(rpath) if rpath is not None and rpath.is_file() else None
    params = dict(ctx.params)
    body = parts_song(notes, sigs, windows, bars, params, repeat,
                      count_inputs(dep["notes"], dep["notesig"]) if params.get("count_from") == "mono" else None)
    doc = {"format": LINES_FORMAT, "params": params, **{k: v for k, v in gdoc.items() if k not in ("notes", "format")},
           **body}
    atomic.write_json(Path(ctx.out_dir) / LINES_FILE, doc)
    c = body["count"]
    hyp = " / ".join(f"{h['k']}파트 {h['p']:.2f}" for h in c.get("hypotheses") or [])
    names = ", ".join(f"{ln['name']} {ln['notes']}음" for ln in body["lines"])
    how = f"지정 {c['forced']}" if c.get("forced") else f"추정 ({hyp})"
    log.info("parts: 기타 %d파트 — %s; %s; 미배정 %d음", c["chosen"], how, names or "-", body["unassigned"])
    for r in c.get("reasons") or []:
        log.info("parts: %s", r)


# parts 2: a reason when a forced part gets no notes; 3: a forced third part never empties a side (review);
# 4: M7b - each note's repeat links (``rep``), the optional tracker
STAGES: dict[str, dict] = {
    "notesig": {"run": run_notesig, "code_version": "1", "params": notesig_params, "device": "cpu",
                "models": lambda cfg: {}},
    "parts": {"run": run_parts, "code_version": "5", "params": parts_params, "device": "cpu",
              "models": lambda cfg: {}},
}
