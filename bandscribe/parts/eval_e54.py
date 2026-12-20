"""E54 (docs/decisions.md): the guitar stem's channels transcribed apart, wired into the pipeline - its measurements.

    python -m bandscribe.parts.eval_e54 g0 <song ...>   # GPU: the G0 items' channels (R3 spans), eval cache
    python -m bandscribe.parts.eval_e54 g0score         # CPU: part count and macro per scenario, mono vs lr
    python -m bandscribe.parts.eval_e54 seed            # E53's channel transcriptions (eval cache) -> the dev jobs' caches
    python -m bandscribe.parts.eval_e54 dev [arm ...]   # dev sheet songs through the pipeline per arm, back to mono
    python -m bandscribe.parts.eval_e54 jpop            # J-pop table (怪獣の花唄 against あいろな's tab, 狭心症 part shares)
    python -m bandscribe.parts.eval_e54 test <exp> <arm ...>  # test view 3 (open_test), pooled values only

Every pipeline arm runs ``bandscribe run <job> --no-ask [--set amt.guitar_channels=lr]`` and leaves the job on the
defaults again at the end (the mono transcription comes from the job's cache). GPU steps stop when a game is running.
Outputs go to ``data/tmp/e54`` (local, not committed).

G0 differs from the pipeline in one way, for its cost: the channels are transcribed on the item's runs of R3 windows
(segments), not whole. The merge, the part count and the assignment are the pipeline's own functions
(``bandscribe.amt.channels.merge``, ``bandscribe.parts.stage.parts_song``).
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bandscribe import atomic, paths

ARMS = ("mono", "lr")  # pipeline arms: lr = amt.guitar_channels=lr; lrv = that + parts.channel_veto_db (E55 mcv)
GAMES = ("league of legends.exe", "valorant-win64")  # the game itself, not the Riot client
JPOP = {"f-07f21d0ec2cb1bb4": "怪獣の花唄", "f-5959ab5fa06d86ad": "狭心症"}  # the two E53 transcribed
E53_SONGS = ("anb", "hbt", "hnn")
TEST_VIEW = "3 phase-3 batch"
VETO_DB = 3.0  # E55 arm mcv: parts.channel_veto_db (= parts.side_db, not tuned)


def out_dir() -> Path:
    d = Path(paths.DATA) / "tmp" / "e54"
    d.mkdir(parents=True, exist_ok=True)
    return d


def game_running() -> str | None:
    try:
        out = subprocess.run(["tasklist"], capture_output=True, text=True, encoding="cp949", errors="replace").stdout
    except OSError:
        return None
    hit = [ln.split()[0] for ln in out.splitlines() if ln and any(g in ln.lower() for g in GAMES)]
    return hit[0] if hit else None


def _no_game(what: str) -> None:
    g = game_running()
    if g:
        raise SystemExit(f"게임 실행 중({g}) - {what} 에서 멈춤")


# ---------------------------------------------------------------------------------------------------- G0


def r3_spans(windows: Sequence[Mapping[str, Any]], gate: Sequence[str] | None = None) -> list[list[float]]:
    """The item's runs of gated windows, [[start_s, end_s], ...], touching windows joined."""
    from bandscribe.amt import channels as CH

    gate = tuple(gate or CH.GATE_LABELS)
    out: list[list[float]] = []
    for w in sorted(windows, key=lambda w: float(w["start_s"])):
        if w.get("label") not in gate:
            continue
        a, b = round(float(w["start_s"]), 6), round(float(w["end_s"]), 6)
        if out and a <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _item_files() -> list[Path]:
    from bandscribe.parts import eval_g0 as G
    from bandscribe.parts import eval_track as ET

    return sorted(ET.cache_dir().glob("*.json")) + sorted(G.cache_dir().glob("*.json"))


def _items_by_song() -> dict[str, list[dict[str, Any]]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in _item_files():
        for it in atomic.read_json(f).get("items") or []:
            it["truth"] = [set(t) for t in it["truth"]]  # JSON keeps lists; the scoring compares sets
            by[it["song"]].append(it)
    return by


def g0_views(song: str, items: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(the views to transcribe, {item id: its spans}): each R3-bearing item's channels on its R3 spans, and every take
    of the song (the truth; already in the eval cache from E27 / G0)."""
    import soundfile as sf

    from bandscribe import audio as AU
    from bandscribe.amt import instruments as I
    from bandscribe.amt.reftx import write_mono_f32
    from bandscribe.parts import eval_track as ET

    work = ET.cache_dir() / "work" / song
    gmask = I.mask_guitar_only()
    views: list[dict[str, Any]] = []
    spans: dict[str, Any] = {}
    takes: set[str] = set()
    for it in items:
        takes.update(str(t) for t in it.get("takes") or {})
        sp = r3_spans(it["windows"])
        if not sp:
            continue
        iid = f"{song}.{it['scenario']}"
        spans[iid] = sp
        x, sr = sf.read(str(work / it["scenario"] / "stem.wav"), dtype="float32", always_2d=True)
        for k, ch in enumerate("LR"):
            w = work / it["scenario"] / f"e54_{ch}.wav"
            sha = write_mono_f32(w, x[:, k], sr)
            views.append({"id": f"{iid}.{ch}", "wav": w, "pcm_sha256": sha, "instruments": gmask, "segments": sp})
    for t in sorted(takes, key=int):
        tw = work / f"take{t}_mono.wav"
        views.append({"id": f"{song}.t{t}", "wav": tw, "pcm_sha256": AU.pcm_sha256(tw), "instruments": gmask})
    return views, spans


def g0_transcribe(songs: Sequence[str]) -> None:
    """GPU: the channels of every R3-bearing item of ``songs`` into the eval cache; their notes to ``g0/<song>.json``."""
    from bandscribe.amt import experiments as AE
    from bandscribe.amt import stage as S
    from bandscribe.config import load_config
    from bandscribe.parts import eval_track as ET

    cfg = load_config()
    params = S.ms_params(cfg)
    by = _items_by_song()
    for song in songs:
        _no_game(song)
        views, spans = g0_views(song, by[song])
        t0 = time.perf_counter()
        raws, info = S.transcribe_views_ms(views, params, cfg, work_dir=ET.cache_dir() / "work" / song / "e54" / "_worker",
                                           cache=AE._eval_cache(), job=None, force_rung=AE.ms_rung(params))
        for v in views:
            if v["id"].endswith((".L", ".R")):
                Path(v["wav"]).unlink(missing_ok=True)
        atomic.write_json(out_dir() / "g0" / f"{song}.json",
                          {"song": song, "spans": spans, "rung": info.get("rung_label"),
                           "notes": {vid: raws[vid].get("notes") or [] for vid in raws}})
        print(song, f"{(time.perf_counter() - t0) / 60:.1f} min", "fresh", len(info.get("fresh_views") or []),
              "items", sorted(spans), flush=True)


def _guitar(notes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    from bandscribe.amt import instruments as I

    return [dict(n) for n in notes if n.get("instrument") in I.GUITAR_CLASSES]


def score_item(it: Mapping[str, Any], notes: Sequence[Mapping[str, Any]], sigs: Sequence[Mapping[str, Any]],
               truth: Sequence[set[str]], params: Mapping[str, Any], count: Any = None) -> dict[str, Any]:
    from bandscribe.parts import eval as PE
    from bandscribe.parts import stage as PS

    body = PS.parts_song(list(notes), list(sigs), list(it["windows"]), list((it.get("grid") or {}).get("bars") or []),
                         dict(params), it.get("repeat"), count)
    pred = [None if n["line"] == PS.UNASSIGNED else str(n["line"]) for n in body["notes"]]
    macro, _ = PE.macro_hungarian(truth, pred)
    return {"k": body["count"]["chosen"], "macro": None if macro is None else round(100 * macro, 2), "n": len(notes),
            "shared": sum(1 for n in body["notes"] if n.get("shared"))}


def g0_score() -> dict[str, Any]:
    """Both arms on every G0 item (CPU). An item without R3 windows is the same in both arms by construction."""
    import numpy as np
    import soundfile as sf

    from bandscribe.amt import channels as CH
    from bandscribe.config import load_config
    from bandscribe.parts import eval as PE
    from bandscribe.parts import eval_track as ET
    from bandscribe.parts import stage as PS
    from bandscribe.router import notesig as N
    from bandscribe.router import split_eval as SE

    params = PS.parts_params(load_config())
    rows = []
    for song, items in sorted(_items_by_song().items()):
        f = out_dir() / "g0" / f"{song}.json"
        doc = atomic.read_json(f) if f.is_file() else None
        for it in items:
            if not it["sys"] or not it["k_true"]:
                continue
            iid = f"{song}.{it['scenario']}"
            mono = score_item(it, it["sys"], it["sigs"], it["truth"], params)
            row = {"song": song, "scenario": it["scenario"], "k_true": it["k_true"], "mono": mono,
                   "r3": sum(1 for w in it["windows"] if w.get("label") in CH.GATE_LABELS), "windows": len(it["windows"])}
            if row["r3"] == 0:
                row["lr"] = dict(mono)
                row["lr55"] = dict(mono)
                row["lr55v"] = dict(mono)
            elif doc is None or iid not in doc["spans"]:
                row["lr"] = row["lr55"] = row["lr55v"] = None  # not transcribed yet
            else:
                nt = doc["notes"]
                merged, rep = CH.merge(_guitar(it["sys"]), _guitar(nt[f"{iid}.L"]), _guitar(nt[f"{iid}.R"]),
                                       it["windows"])
                stem, sr = sf.read(str(ET.cache_dir() / "work" / song / it["scenario"] / "stem.wav"), dtype="float32",
                                   always_2d=True)
                sigs = N.signatures(stem, sr, merged) if merged else []
                ref: dict[str, list] = {}
                for t, line in (it.get("takes") or {}).items():
                    ref.setdefault(line, []).extend(_guitar(nt.get(f"{song}.t{t}") or []))
                active = {ln for ln, ns in ref.items() if len(ns) >= PE.MIN_REF_NOTES}
                truth = [t & active for t in SE.match(merged, ref)]
                row["lr"] = {**score_item(it, merged, sigs, truth, params),
                             "channels": {k: rep[k] for k in ("lr_windows", "gated_windows", "collapsed_windows")},
                             "sides": {k: rep["notes"][k] for k in ("L", "R", "LR", "mono_kept")}}
                # E55: the part count from the mono pass (the item's own notes and signatures)
                row["lr55"] = score_item(it, merged, sigs, truth, params, (list(it["sys"]), list(it["sigs"])))
                row["lr55v"] = score_item(it, merged, sigs, truth, {**params, "channel_veto_db": VETO_DB},
                                          (list(it["sys"]), list(it["sigs"])))
            rows.append(row)
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["scenario"]].append(r)
        if r["lr"] and (r["lr"]["k"], r["lr"]["macro"]) != (r["mono"]["k"], r["mono"]["macro"]):
            print(f"{r['scenario']:4s} {r['song'][:34]:34s} k_true {r['k_true']} R3 {r['r3']}/{r['windows']} "
                  f"mono k {r['mono']['k']} macro {r['mono']['macro']} -> lr k {r['lr']['k']} macro {r['lr']['macro']} "
                  f"| lr55 k {r['lr55']['k']} macro {r['lr55']['macro']} | lr55v {r['lr55v']['macro']} {r['lr'].get('sides')} {r['lr'].get('channels')}",
                  flush=True)
    print()
    summary = {}
    for sc, rs in sorted(by.items()):
        done = [r for r in rs if r["lr"] is not None]

        def m(arm: str, rr: list[dict[str, Any]] = done) -> float:
            v = [r[arm]["macro"] for r in rr if r[arm]["macro"] is not None]
            return round(float(np.mean(v)), 2) if v else float("nan")

        s = summary[sc] = {"n": len(rs), "done": len(done), "count_mono": sum(r["mono"]["k"] == r["k_true"] for r in done),
                           "macro_mono": m("mono")}
        for arm in ("lr", "lr55", "lr55v"):
            s[f"count_{arm}"] = sum(r[arm]["k"] == r["k_true"] for r in done)
            s[f"macro_{arm}"] = m(arm)
            s[f"new_oversplit_{arm}"] = sum(1 for r in done if r[arm]["k"] > r["k_true"] and r["mono"]["k"] <= r["k_true"])
        print(f"{sc:4s} n {s['done']}/{s['n']}  count {s['count_mono']} / {s['count_lr']} / {s['count_lr55']} / "
              f"{s['count_lr55v']}  macro {s['macro_mono']:6.2f} / {s['macro_lr']:6.2f} / {s['macro_lr55']:6.2f} / "
              f"{s['macro_lr55v']:6.2f}  new over-splits {s['new_oversplit_lr']} / {s['new_oversplit_lr55']} / "
              f"{s['new_oversplit_lr55v']}   (mono / E54 lr / E55 mc / E55 mcv)", flush=True)
    atomic.write_json(out_dir() / "g0_score.json", {"rows": rows, "summary": summary})
    return summary


# ---------------------------------------------------------------------------------------- pipeline arms


def run_job(job: str, arm: str) -> float:
    """``bandscribe run`` the job on ``arm``; seconds taken. Raises on a failed run."""
    cmd = [sys.executable, "-m", "bandscribe", "run", job, "--no-ask"]
    if arm in ("lr", "lrv"):
        cmd += ["--set", "amt.guitar_channels=lr"]
    if arm == "lrv":
        cmd += ["--set", f"parts.channel_veto_db={VETO_DB}"]
    env = paths.child_env({"PYTHONIOENCODING": "utf-8", "COLUMNS": "160"})
    t0 = time.perf_counter()
    log = out_dir() / "logs" / f"{job}.{arm}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w", encoding="utf-8") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if rc:
        raise SystemExit(f"{job} {arm}: rc {rc} (로그 {log})")
    return time.perf_counter() - t0


def channels_report(job: str) -> dict[str, Any] | None:
    from bandscribe.tab import health as HL

    d = HL.stage_dirs(Path(paths.JOBS) / job).get("amt_gtr")
    p = None if d is None else Path(d) / "channels.json"
    if p is None or not p.is_file():
        return None
    r = atomic.read_json(p)
    return {k: r.get(k) for k in ("lr_windows", "gated_windows", "collapsed_windows", "lr_s", "notes", "skipped")}


def seed() -> None:
    """E53 transcribed ANB, HBT, HNN, 怪獣の花唄 and 狭心症's channels exactly as ``amt_gtr`` does (same view PCM, mask, params, rung):
    copy those eval-cache entries into each job's own transcription cache, so the lr run does not redo them."""
    import soundfile as sf

    from bandscribe.amt import cache as C
    from bandscribe.amt import experiments as AE
    from bandscribe.amt import instruments as I
    from bandscribe.amt import stage as S
    from bandscribe.amt.reftx import write_mono_f32
    from bandscribe.config import load_config
    from bandscribe.eval import sheets as SH
    from bandscribe.tab import health as HL

    cfg = load_config()
    params = S.amt_gtr_params(cfg)
    sha = S._ms_model_sha(params)
    label = S.ms_ladder(params)[0][0]
    cp = S._ms_cache_params(params)
    ev = AE._eval_cache()
    songs = {s.id: s.job for s in SH.load_songs()[0]}
    for sid, job in [(sid, songs[sid]) for sid in E53_SONGS] + [(name, job) for job, name in JPOP.items()]:
        d = HL.stage_dirs(Path(paths.JOBS) / job)
        mask = I.sort_mt3(atomic.read_json(d["instr"] / "instrumentation.json")["masks"]["guitar_pass"])
        x, sr = sf.read(str(d["sep"] / "stems" / "guitar.wav"), dtype="float32", always_2d=True)
        jc = C.AmtCache(C.job_cache_root(SimpleStore(), job))
        for k in range(2):
            tmp = out_dir() / "seed.wav"
            vsha = write_mono_f32(tmp, x[:, k], sr)
            tmp.unlink(missing_ok=True)
            key = C.amt_key("muscriptor", params.get("muscriptor_version"), sha, vsha, mask, dict(cp),
                            S.CACHE_CODE_VERSION, label)
            hit = ev.get(key)
            print(sid, "LR"[k], "eval cache", "hit" if hit else "miss", "job cache", "has" if jc.get(key) else "-",
                  flush=True)
            if hit is not None and jc.get(key) is None:
                jc.put(key, hit)


class SimpleStore:
    def job_dir(self, song_key: str) -> Path:
        return Path(paths.JOBS) / song_key


def sheet_arms(songs: Sequence[Any], split: str, access: Any = None, *, per_song: bool,
               arms: Sequence[str] = ARMS) -> dict[str, Any]:
    """Each song on mono, then lr (scored after each), then back on mono. Pooled values per arm; per-song values only
    when ``per_song`` (dev)."""
    from bandscribe.eval import sheets as SH

    res: dict[str, Any] = {"arms": {}, "channels": {}, "run_s": defaultdict(dict)}
    for arm in arms:
        for s in songs:
            if arm != "mono":
                _no_game(f"{s.id} {arm}")
            res["run_s"][s.id][arm] = round(run_job(s.job, arm), 1)
            if arm != "mono":
                res["channels"][s.id] = channels_report(s.job)
        doc = SH.evaluate(list(songs), split=split, access=access)
        res["arms"][arm] = doc
        p = doc["pooled"]
        print(f"{arm:4s} merged {p['merged']['F1']} parts {p['parts']['F1']} bass {p['bass']['F1']} "
              f"phrases {p['phrases']['practisable_share']} ({p['phrases']['phrases']})", flush=True)
        if per_song:
            for r in doc["songs"]:
                print(f"     {r['song']:4s} merged {r['merged']['F1']} gtr1 {r['part_gtr1']['F1']} gtr2 {r['part_gtr2']['F1']} "
                      f"bass {r['bass']['F1']}", flush=True)
    for s in songs:
        run_job(s.job, "mono")
    return res


def dev(arms: Sequence[str] = ARMS) -> None:
    from bandscribe.eval import sheets as SH

    songs = [s for s in SH.load_songs()[0] if s.split == "dev"]
    res = sheet_arms(songs, "dev", per_song=True, arms=list(arms))
    for sid, ch in res["channels"].items():
        print(sid, json.dumps(ch, ensure_ascii=False), "run s", res["run_s"][sid], flush=True)
    atomic.write_json(out_dir() / f"dev_{'_'.join(arms)}.json", res)


def test(exp: str, arms: Sequence[str]) -> None:
    """Test view 3: pooled values of the arms only (the per-song table stays in test_view3.json, unread)."""
    from bandscribe.eval import sheets as SH

    songs = [s for s in SH.load_songs()[0] if s.split == "test"]
    access = SH.open_test(exp, TEST_VIEW, songs=[s.id for s in songs])
    res = sheet_arms(songs, "test", access, per_song=False, arms=list(arms))
    atomic.write_json(out_dir() / "test_view3.json", res)
    for arm in arms:
        p = res["arms"][arm]["pooled"]
        print(arm, "pooled", json.dumps({k: p[k]["F1"] for k in ("merged", "merged_drift", "parts", "bass")}),
              "phrases", p["phrases"]["practisable_share"], flush=True)
    print("channels", json.dumps({k: (v or {}).get("lr_windows") for k, v in res["channels"].items()}), flush=True)


def jpop() -> None:
    """怪獣の花唄 against あいろな's tab (E51-E53's read) and the part shares of the J-pop songs, mono vs lr."""
    from collections import Counter

    from bandscribe.eval import sheets as SH
    from bandscribe.tab import health as HL
    from bandscribe.tabvid import sheet as TS

    read = Path(paths.EVAL) / "tabvid" / "read" / "gYCVIX5VtGw_n6.json"
    align = Path(paths.EVAL) / "tabvid" / "read" / "gYCVIX5VtGw_n6_t1.align.json"
    res: dict[str, Any] = {}
    for arm in ARMS:
        for job, name in JPOP.items():
            if arm == "lr":
                _no_game(f"{name} lr")
            run_job(job, arm)
            d = HL.stage_dirs(Path(paths.JOBS) / job)
            lines = atomic.read_json(d["parts"] / "guitar_lines.json")
            share = Counter(str(n.get("line")) for n in lines.get("notes") or [])
            tot = max(1, sum(share.values()))
            row = {"parts": lines["count"]["chosen"], "share": {k: round(100 * v / tot, 1) for k, v in sorted(share.items())},
                   "shared": sum(1 for n in lines.get("notes") or [] if n.get("shared")),
                   "channels": channels_report(job) if arm == "lr" else None}
            if name == "怪獣の花唄" and read.is_file():
                doc = json.loads(read.read_text(encoding="utf-8"))
                tr = doc["tracks"][0]
                keep = {b["number"] for b in tr["bars"] if b["agree"] >= 0.8}
                part = TS.to_sheet_part(tr["bars"], n_strings=6)
                times = {b["number"]: b.get("t") for b in tr["bars"]}
                al = json.loads(align.read_text(encoding="utf-8"))
                o = SH.ours(Path(paths.JOBS) / job)
                tab = {}
                for ln in ["all"] + sorted({x[2] for x in o.guitar if x[2] not in ("u", "None")}):
                    est = o.guitar if ln == "all" else sorted([x for x in o.guitar if x[2] == ln] +
                                                              [x for x in o.guitar_shared if x[2] != ln])
                    r = TS.score_time(part, times, al["path"], o.tempo, est, tuning=TS.GUITAR, bars=keep)
                    last = [b for b in r["blocks"] if b["last"] >= 130]
                    tab[ln] = {**{k: r["drifting"][k] for k in ("F1", "P", "R")}, "n": len(est),
                               "last_chorus_R": [b["R"] for b in last]}
                row["tab"] = tab
            res.setdefault(name, {})[arm] = row
            print(arm, name, json.dumps(row, ensure_ascii=False), flush=True)
    for job in JPOP:
        run_job(job, "mono")
    atomic.write_json(out_dir() / "jpop.json", res)


def main(argv: Sequence[str]) -> None:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    cmd, rest = argv[0], list(argv[1:])
    if cmd == "g0":
        g0_transcribe(rest or sorted(_items_by_song()))
    elif cmd == "g0score":
        g0_score()
    elif cmd == "dev":
        dev(rest or ARMS)
    elif cmd == "test":  # test <exp id> <arm ...>, e.g. test E55 mono lr
        test(rest[0], rest[1:])
    elif cmd in ("seed", "jpop"):
        {"seed": seed, "jpop": jpop}[cmd]()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
