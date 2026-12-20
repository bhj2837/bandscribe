"""E54: the guitar stem's channels transcribed apart in R3 windows (bandscribe.amt.channels and its wiring)."""
from __future__ import annotations

from bandscribe.amt import channels as CH
from bandscribe.amt import stage as S
from bandscribe.config import Config
from bandscribe.pipeline import graph


def n(t, p, d=0.2, ins="distorted_electric_guitar"):
    return {"onset_s": t, "offset_s": t + d, "pitch": p, "velocity": 90, "instrument": ins}


def w(a, b, label):
    return {"start_s": a, "end_s": b, "label": label}


def test_union_marks_both_channels_once():
    left = [n(1.00, 40), n(2.0, 52)]
    right = [n(1.03, 40), n(1.00, 47), n(2.2, 52)]
    out = CH.union(left, right)
    sides = sorted((x["onset_s"], x["pitch"], x["side"]) for x in out)
    assert sides == [(1.0, 40, "LR"), (1.0, 47, "R"), (2.0, 52, "L"), (2.2, 52, "R")]


def test_union_matches_one_to_one():
    out = CH.union([n(1.0, 40)], [n(1.01, 40), n(1.02, 40)])
    assert sorted(x["side"] for x in out) == ["LR", "R"]


def test_merge_uses_channels_only_in_r3_windows():
    mono = [n(1.0, 40), n(5.0, 45), n(9.0, 50)]
    left = [n(1.0, 41), n(5.0, 46), n(9.0, 51)]
    right = [n(5.1, 60)]
    wins = [w(0, 4, "R0"), w(4, 8, "R3"), w(8, 12, "R2")]
    out, rep = CH.merge(mono, left, right, wins)
    assert [(x["pitch"], x.get("side")) for x in out] == [(40, None), (46, "L"), (60, "R"), (50, None)]
    assert rep["lr_windows"] == 1 and rep["gated_windows"] == 1 and rep["notes"]["mono_kept"] == 2
    assert [r["use"] for r in rep["windows"]] == ["mono", "lr", "mono"]


def test_merge_keeps_mono_outside_windows():
    out, _ = CH.merge([n(20.0, 40)], [n(20.0, 41)], [], [w(0, 4, "R3")])
    assert [(x["pitch"], x.get("side")) for x in out] == [(40, None)]


def test_collapsed_channel_falls_back_to_mono():
    mono = [n(4.0 + 0.5 * k, 40) for k in range(8)]
    burst = [n(4.0 + 0.01 * k, 50 + k % 5, d=0.02) for k in range(300)]  # ANB-like: dense and short
    out, rep = CH.merge(mono, [n(4.0, 41)], burst, [w(4, 8, "R3")])
    assert all("side" not in x for x in out) and len(out) == 8
    assert rep["collapsed_windows"] == 1 and "R" in rep["windows"][0]["collapse"]


def test_collapse_rules():
    mono = [n(k * 0.25, 40) for k in range(20)]  # 4 notes/s over 5 s
    assert CH.collapse([n(k * 0.1, 40) for k in range(50)], mono, 5.0) is None  # 10/s, not short
    assert CH.collapse([n(k * 0.01, 40) for k in range(150)], mono, 5.0).startswith("dense")  # 30/s > 3*4+10
    assert CH.collapse([n(k * 0.2, 40, d=0.03) for k in range(25)], mono, 5.0).startswith("short")
    assert CH.collapse([n(k * 0.2, 40, d=0.03) for k in range(10)], mono, 5.0) is None  # too few to judge


def test_side_sigs():
    notes = [{**n(1, 40), "side": "L"}, {**n(1, 41), "side": "R"}, {**n(1, 42), "side": "LR"}, n(1, 43)]
    sigs = [{"ild_db": -1.0, "coh": 0.3}, {"ild_db": -9.0, "coh": 0.5}, {"ild_db": 0.5, "coh": 0.9}, {"ild_db": None}]
    out = CH.side_sigs(notes, sigs)
    assert out[0]["ild_db"] == CH.SIDE_ILD_DB and out[0]["coh"] == 1.0
    assert out[1]["ild_db"] == -9.0
    assert out[2] == sigs[2] and out[3] == sigs[3]


def test_default_key_and_graph_unchanged():
    base = S.amt_gtr_params(Config())
    assert "channels" not in base
    assert graph.deps_of(Config())["amt_gtr"] == graph.DEPS["amt_gtr"]
    assert [s.deps for s in graph.build_stages(Config(), "notes") if s.name == "amt_gtr"] == [["stems", "instr"]]


def test_lr_params_and_deps():
    cfg = Config.model_validate({"amt": {"guitar_channels": "lr"}})
    p = S.amt_gtr_params(cfg)
    assert p["channels"]["mode"] == "lr" and p["channels"]["gate_labels"] == ["R3"]
    names = graph.selected("notes", cfg)
    assert "router" in names and "sep" in names
    st = {s.name: s for s in graph.build_stages(cfg, "notes")}
    assert set(st["amt_gtr"].deps) == {"stems", "instr", "sep", "router"}
    assert "amt_gtr" in graph.descendants({"router"}, cfg) and "amt_gtr" not in graph.descendants({"router"})


def test_merge_channels_doc():
    raws = {"guitar_mono": {"view": "guitar_mono", "notes": [n(1.0, 40), n(9.0, 50)]},
            "guitar_L": {"notes": [n(1.0, 41)]}, "guitar_R": {"notes": [n(1.0, 41), n(1.5, 60)]}}
    params = S.amt_gtr_params(Config.model_validate({"amt": {"guitar_channels": "lr"}}))
    doc, rep = S.merge_channels(raws, params, [w(0, 4, "R3"), w(8, 12, "R0")])
    assert doc["view"] == "guitar_mono"
    assert [(x["pitch"], x.get("side")) for x in doc["notes"]] == [(41, "LR"), (60, "R"), (50, None)]
    assert doc["channels"]["notes"]["LR"] == 1 and "windows" not in doc["channels"]


def _two_channel_song(ild):
    notes, sigs = [], []
    for k in range(40):  # two guitars, one per channel, plus a unison note both channels heard
        t = 0.25 * k
        notes += [{**n(t, 40 + k % 3), "side": "L"}, {**n(t + 0.01, 64 + k % 4), "side": "R"}]
        bad = k % 10 == 3  # the stem's ILD at this left note's harmonics points the wrong way
        sigs += [{"ild_db": -ild / 2 if bad else ild, "coh": 0.9}, {"ild_db": -ild, "coh": 0.9}]
    notes.append({**n(5.05, 52), "side": "LR"})
    sigs.append({"ild_db": 0.0, "coh": 0.9})
    order = sorted(range(len(notes)), key=lambda i: notes[i]["onset_s"])
    wins = [{"start_s": 2.5 * j, "end_s": 2.5 * (j + 1), "label": "R3", "section": j // 2} for j in range(4)]
    return [notes[i] for i in order], [sigs[i] for i in order], wins


def test_parts_follow_channels_once_counted_two():
    from bandscribe.parts import stage as PS

    notes, sigs, wins = _two_channel_song(6.0)
    body = PS.parts_song(notes, sigs, wins, [], PS.parts_params(Config()))
    assert body["count"]["chosen"] == 2 and body["count"]["channels"]
    line_of = {}
    for x in body["notes"]:
        if x.get("side") in ("L", "R"):
            line_of.setdefault(x["side"], set()).add(x["line"])
    assert len(line_of["L"]) == 1 and len(line_of["R"]) == 1 and line_of["L"] != line_of["R"]
    shared = [x for x in body["notes"] if x["shared"]]
    assert len(shared) == 1 and shared[0]["pitch"] == 52
    assert sorted({x["ild_db"] for x in body["notes"]}) == [-6.0, -3.0, 0.0, 6.0]  # measured ILD kept in the output


def test_wide_double_stays_one_part():
    """A wide double's channel notes sit near 0 dB: the measured count says one part, and no note is shared."""
    from bandscribe.parts import stage as PS

    notes, sigs, wins = _two_channel_song(0.3)
    body = PS.parts_song(notes, sigs, wins, [], PS.parts_params(Config()))
    assert body["count"]["chosen"] == 1 and "channels" not in body["count"]
    assert not any(x["shared"] for x in body["notes"])


def test_sheet_per_part_counts_shared_notes_in_both_parts():
    from pathlib import Path
    from types import SimpleNamespace

    from bandscribe.eval import sheets as SH

    tempo = SimpleNamespace(beat_to_time=lambda b: float(b) * 0.5)  # 120 BPM, beat 0 at 0 s
    g1 = [SH.SheetBar(0, 0, 4, [40, 52]), SH.SheetBar(1, 4, 4, [41])]
    g2 = [SH.SheetBar(0, 0, 4, [64, 52]), SH.SheetBar(1, 4, 4, [65])]
    guitar = [(0.1, 40, "1"), (0.2, 64, "2"), (0.5, 52, "1"), (2.1, 41, "1"), (2.2, 65, "2")]
    o = SH.Ours(Path("."), "q", "g", tempo, {0, 4}, 8, guitar, [], [(t, p) for t, p, _ in guitar],
                guitar_shared=[(0.5, 52, "1")])
    mapping, parts = SH.per_part(o, [g1, g2], lambda _b: 0)
    assert mapping == {"gtr1": "1", "gtr2": "2"}
    assert parts["gtr1"].f1 == 100.0 and parts["gtr2"].f1 == 100.0
    o.guitar_shared = []
    assert SH.per_part(o, [g1, g2], lambda _b: 0)[1]["gtr2"].fn == 1


def test_count_from_mono_pass_keeps_a_double_one_part():
    """E55: a wide double's channels can look like two sides note by note; the count reads the mono pass instead."""
    from bandscribe.parts import stage as PS

    notes, sigs, wins = _two_channel_song(6.0)  # merged notes: each channel's notes measured on its side
    mono = [n(0.25 * k, 40 + k % 3) for k in range(40)]
    mono_sigs = [{"ild_db": 0.2 * (-1) ** k, "coh": 0.5} for k in range(40)]  # the double: centred in the mono pass
    params = {**PS.parts_params(Config.model_validate({"amt": {"guitar_channels": "lr"}}))}
    assert params["count_from"] == "mono"
    body = PS.parts_song(notes, sigs, wins, [], params, None, (mono, mono_sigs))
    assert body["count"]["chosen"] == 1 and body["count"]["count_from"] == "mono"
    assert not any(x["shared"] for x in body["notes"])
    # two parts in the mono pass: the channels' notes follow their channel
    mono_sigs = [{"ild_db": 6.0 if k % 2 else -6.0, "coh": 0.9} for k in range(80)]
    mono = [n(0.125 * k, 40 + k % 3 if k % 2 else 64 + k % 4) for k in range(80)]
    body = PS.parts_song(notes, sigs, wins, [], params, None, (mono, mono_sigs))
    assert body["count"]["chosen"] == 2 and body["count"]["channels"]
    assert len({x["line"] for x in body["notes"] if x.get("side") == "L"}) == 1
    # a forced count (--parts) uses the channels whatever the mono pass says
    body = PS.parts_song(notes, sigs, wins, [], {**params, "k": 2}, None, (mono, [{"ild_db": 0.0}] * 80))
    assert body["count"]["chosen"] == 2 and body["count"]["forced"] == 2


def test_side_sigs_veto_keeps_the_other_sides_bleed():
    notes = [{**n(1, 40), "side": "R"}, {**n(1, 41), "side": "R"}, {**n(1, 42), "side": "L"}]
    sigs = [{"ild_db": 5.0, "coh": 0.9}, {"ild_db": 1.0, "coh": 0.9}, {"ild_db": -2.0, "coh": 0.9}]
    out = CH.side_sigs(notes, sigs, veto_db=3.0)
    assert out[0] == sigs[0]  # clearly left: the left guitar's bleed in the right channel
    assert out[1]["ild_db"] == -CH.SIDE_ILD_DB and out[2]["ild_db"] == CH.SIDE_ILD_DB
    assert CH.side_sigs(notes, sigs)[0]["ild_db"] == -CH.SIDE_ILD_DB  # off: the channel wins (E54)
