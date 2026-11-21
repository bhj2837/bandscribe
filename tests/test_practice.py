"""Practice songs (``bandscribe.practice``): tuning, rhythm, bar times, the score, the time map, the viewer routes."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

import numpy as np
import pytest

from bandscribe.practice import build as B


def test_parse_tuning():
    assert B.parse_tuning(None, 6) == [40, 45, 50, 55, 59, 64]
    assert B.parse_tuning("-1", 6) == [39, 44, 49, 54, 58, 63]
    assert B.parse_tuning("D A D G B E", 6) == [38, 45, 50, 55, 59, 64]
    assert B.parse_tuning("E2 A2 D3 G3 B3 E4", 6) == [40, 45, 50, 55, 59, 64]
    assert B.parse_tuning(None, 4) == [28, 33, 38, 43]
    with pytest.raises(B.PracticeError):
        B.parse_tuning("E A D", 6)


def test_untied_lengths():
    # on the beat: whole beats up to the gap, else an 8th or a 16th; half beat: an 8th; a 16th place: a 16th
    assert B._untied(0, 96) == 96
    assert B._untied(0, 60) == 48
    assert B._untied(0, 30) == 24
    assert B._untied(0, 12) == 12
    assert B._untied(24, 72) == 24
    assert B._untied(12, 36) == 12
    assert B._untied(36, 12) == 12


def _bars(n, cols=((0.0, 6, 3), (0.5, 1, 0))):
    return [{"bar": i + 1, "numerator": 4, "columns": [{"phase": ph, "notes": [{"string": s, "fret": f, "dead": False,
                                                                                 "tied": False}]}
                                                        for ph, s, f in cols]} for i in range(n)]


def test_phase_margins_are_taken_out():
    # 8 even 8ths drawn between 0.15 and 0.89 (青春コンプレックス): back onto the 8th grid
    drawn = [0.149, 0.254, 0.36, 0.483, 0.568, 0.675, 0.789, 0.885]
    bars = [{"bar": i + 1, "numerator": 4, "columns": [{"phase": p, "notes": []} for p in drawn]} for i in range(5)]
    left, right = B.phase_pads(bars)
    assert 0.13 < left < 0.16 and 0.0 <= right < 0.05
    ph = [c["phase"] for c in B.unpad(bars, (left, right))[0]["columns"]]
    assert np.allclose(np.array(ph) * 8, np.arange(8), atol=0.35)
    assert B.phase_pads(bars[:2]) == (0.0, 0.0)  # too few full bars: left as read


def test_bar_times_interpolate_and_extrapolate():
    sheet = _bars(6)
    read = [{"number": 2, "t": 10.0}, {"number": 4, "t": 14.0}]  # bars 1, 3, 5, 6 have no time
    t = B.bar_times(sheet, read)
    assert t == [8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
    with pytest.raises(B.PracticeError):
        B.bar_times(sheet, [{"number": 2, "t": 1.0}])


def test_local_linear_straightens_page_steps():
    raw = [0.0, 1.0, 2.0, 3.5, 3.6, 3.7, 6.0, 7.0, 8.0, 9.5, 9.6, 9.7]  # page anchors in steps
    sm = B.local_linear(raw, half=3)
    d = np.diff(sm)
    assert np.all(d > 0) and d.std() < np.diff(raw).std()


def test_smooth_map_rises_and_inverts():
    path = [(v, v + 5 + (0.6 if v % 3 == 0 else -0.4)) for v in range(0, 40)]
    m = B.smooth_map(path)
    v = np.array([p[0] for p in m]); s = np.array([p[1] for p in m])
    assert np.all(np.diff(v) > 0) and np.all(np.diff(s) > 0)
    assert abs(np.median(s - v) - 4.6) < 0.5
    assert B.lin_interp(-2.0, list(v), list(s)) == pytest.approx(s[0] - 2.0)  # slope 1 outside


def test_score_tex_syncs_every_bar():
    sheet = _bars(3)
    tex = B.score_tex("t", sheet, [1.0, 2.5, 4.0, 5.5], [40, 45, 50, 55, 59, 64])
    assert "\\staff {tabs}" in tex and "\\tuning (E4 B3 G3 D3 A2 E2)" in tex
    assert re.findall(r"\\sync \((\d+) 0 (\d+)\)", tex) == [("0", "1000"), ("1", "2500"), ("2", "4000")]
    body = [ln for ln in tex.splitlines() if ln.endswith("|")]
    assert len(body) == 3 and "3.6" in body[0] and "0.1" in body[0] and "{t}" not in tex


def test_score_tex_lead_in_bar():
    tex = B.score_tex("t", _bars(2), [2.0, 3.5, 5.0], [40, 45, 50, 55, 59, 64], lead_in=True)
    body = [ln for ln in tex.splitlines() if ln.endswith("|")]
    assert len(body) == 3 and body[0].endswith("r.1 |")  # an empty bar first, to click and count in
    assert re.findall(r"\\sync \((\d+) 0 (\d+)\)", tex) == [("0", "0"), ("1", "2000"), ("2", "3500")]


def test_precise_map_finds_the_offset_and_ignores_a_repeat():
    rng = np.random.default_rng(0)
    fps = 50.0
    verse, chorus = rng.normal(size=int(30 * fps)), rng.normal(size=int(12 * fps))
    song = np.concatenate([verse, chorus, verse[::-1], chorus, rng.normal(size=int(10 * fps))])
    off = int(0.3 * fps)
    video = song[off:off + int(70 * fps)] + 0.3 * rng.normal(size=int(70 * fps))  # the record, 0.3 s in
    m, info = B.precise_map(video, song, fps)
    offs = np.array([p[1] - p[0] for p in m])
    assert info["offset_s"] == pytest.approx(0.3, abs=0.03)
    assert np.all(np.abs(offs - 0.3) < 0.05)  # the second chorus is not taken for the first
    # a cut: the video drops 10 s of the song after 40 s
    cut = np.concatenate([song[off:off + int(40 * fps)], song[off + int(50 * fps):off + int(80 * fps)]])
    m2, _ = B.precise_map(cut + 0.3 * rng.normal(size=len(cut)), song, fps)
    late = [p[1] - p[0] for p in m2 if p[0] > 50]
    assert late and abs(np.median(late) - 10.3) < 0.1


def test_snap_to_bar_lines_pairs_in_order():
    lines = [1.26 * k for k in range(40)]
    rng = np.random.default_rng(1)
    tab = [x + rng.uniform(-0.5, 0.5) for x in lines[3:33]]  # page times: up to 0.5 s off, a bar or more apart
    out, info = B.snap_to_bar_lines(tab, lines)
    assert out == pytest.approx(lines[3:33]) and info["paired"] == 30
    far = [x + 3.0 for x in tab]  # nowhere near the lines: refused
    assert B.snap_to_bar_lines(far, [0.0, 10.0, 20.0, 30.0, 40.0])[0] is None


def test_chroma_lag_finds_a_shift():
    fps = 10.0
    sheet = [{"bar": i + 1, "numerator": 4, "columns": [{"phase": 0.0, "notes": [
        {"string": 5, "fret": [0, 3, 5, 2][i % 4], "dead": False, "tied": False}]}]} for i in range(16)]
    times = [float(i) for i in range(17)]
    tun = [40, 45, 50, 55, 59, 64]
    ch = np.full((12, 200), 1e-3)
    for i in range(16):  # the sound plays each bar's pitch class 0.6 s late
        pc = (45 + [0, 3, 5, 2][i % 4]) % 12
        ch[pc, int((i + 0.6) * fps):int((i + 0.6 + 0.5) * fps)] = 1.0
    ch = ch / np.linalg.norm(ch, axis=0, keepdims=True)
    lag, sep = B.chroma_lag(sheet, times, tun, lambda x: x, ch, fps, max_s=2.0)
    assert lag == pytest.approx(0.6, abs=0.11) and sep > 1.0


def _get(url):
    try:
        r = urllib.request.urlopen(url)
        return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def test_viewer_practice_routes(tmp_path, monkeypatch):
    from bandscribe import paths
    from bandscribe.tab import viewer

    data = tmp_path / "data"
    song = data / "practice" / "vid_n6_t1"
    song.mkdir(parents=True)
    (data / "a.webm").write_bytes(b"0123456789")
    outside = tmp_path / "outside.webm"
    outside.write_bytes(b"x")
    meta = {"format": B.FORMAT, "id": "vid_n6_t1", "title": "곡", "bars": 2, "bar_times": [0, 1, 2], "tuning": [40] * 6,
            "sources": {"video": {"label": "영상 원음", "file": str(data / "a.webm")},
                        "song": {"label": "원곡", "file": str(outside)}}, "map": None, "quality": "usable"}
    (song / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (song / "score.alphatex").write_text("\\title \"t\"\n", encoding="utf-8")
    monkeypatch.setattr(paths, "DATA", data)
    at = tmp_path / "at"
    at.mkdir()
    (at / "alphaTab.min.js").write_text("//", encoding="utf-8")
    jobs = tmp_path / "jobs"
    jobs.mkdir()
    httpd, _t = viewer.serve(None, port=0, edit=False, jobs_root=jobs, alphatab=at)
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        st, body = _get(base + "/practice")
        assert st == 200 and "/p/vid_n6_t1/".encode() in body
        st, body = _get(base + "/api/practice")
        assert json.loads(body)["songs"][0]["sources"] == ["영상 원음", "원곡"]
        assert _get(base + "/p/vid_n6_t1/")[0] == 200
        st, body = _get(base + "/p/vid_n6_t1/meta.json")
        pub = json.loads(body)
        assert all("file" not in s for s in pub["sources"].values())  # no disk paths to the page
        assert _get(base + "/p/vid_n6_t1/audio/video") == (200, b"0123456789")
        assert _get(base + "/p/vid_n6_t1/audio/song")[0] == 404  # outside the data folder
        assert _get(base + "/p/nope/")[0] == 404
        assert _get(base + "/p/..%2Fx/")[0] == 404
    finally:
        httpd.shutdown()


def _gp_frame(x0, x1, xc, w=600, h=300):
    """A frame like a Guitar Pro playback video: white page, the bar shaded yellow, a thin cyan cursor in it."""
    img = np.full((h, w, 3), 247, dtype=np.uint8)
    img[60:240, x0:x1 + 1] = (245, 246, 212)
    img[60:240, xc:xc + 4] = (216, 233, 212)
    img[10:40, 50:200] = (240, 235, 150)  # a yellowish patch above the score (the playing video)
    return img


def test_cursor_frame_sample():
    from bandscribe.practice import cursor as C

    x0, x1, xc = C.frame_sample(_gp_frame(100, 300, 180))
    assert abs(x0 - 100) <= 1 and abs(x1 - 300) <= 1 and abs(xc - 180) <= 1
    assert C.frame_sample(np.full((300, 600, 3), 247, dtype=np.uint8)) is None


def test_cursor_bar_starts_from_bar_changes():
    from bandscribe.practice import cursor as C

    D, start0, fps = 1.25, 0.1, 5.0
    samples = []
    for i in range(int(12 * D * fps)):
        t = i / fps
        k = int((t - start0) // D)
        if k < 0 or k >= 12:
            continue
        u = (t - start0 - k * D) / D
        x0, x1 = 100 + 10 * (k % 3), 400
        samples.append((t, x0, x1, int(x0 + (0.12 + 0.86 * u) * (x1 - x0))))
    starts, info = C.bar_starts(samples, 12, (0.12, 0.02))
    assert info["bars_seen"] == 12 and starts is not None
    assert np.allclose(starts[:12], [start0 + k * D for k in range(12)], atol=0.06)
    assert C.bar_starts(samples, 20, (0.12, 0.02))[0] is None  # the cursor went through 12 bars, not 20


def _strip_frame():
    """A frame like a tab-strip video: faint tab lines, bold fret digits, the first bar shaded pink with its last
    column red, small red bar numbers above the bar lines."""
    from PIL import Image, ImageDraw, ImageFont

    from bandscribe.tabvid import glyphs as G

    w, h = 1000, 300
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    fonts = sorted(G.font_dir().glob("arialbd.ttf")) or sorted(G.font_dir().glob("*.ttf"))
    big = ImageFont.truetype(str(fonts[0]), 22)
    small = ImageFont.truetype(str(fonts[0]), 13)
    lines = [100 + 20 * i for i in range(6)]
    xs = [10, 330, 650, 970]
    d.rectangle([xs[0] + 1, 60, xs[1] - 1, 240], fill=(255, 228, 230))
    for y in lines:
        d.line([(0, y), (w, y)], fill=(238, 238, 238), width=1)
    for x in xs:
        d.line([(x, lines[0]), (x, lines[-1])], fill=(150, 150, 150), width=1)
    for j, x in enumerate(xs[:-1]):
        d.text((x + 3, 76), str(15 + j), font=small, fill=(200, 30, 30))
        for c in range(4):
            cx = x + 40 + 70 * c
            colour = (200, 30, 30) if (j == 0 and c == 3) else (60, 60, 60)
            d.text((cx, lines[3]), "5", font=big, fill=colour, anchor="mm")
            d.text((cx, lines[4]), "10" if j == 2 else "6", font=big, fill=colour, anchor="mm")
    return np.asarray(img)


def test_strip_frame_reading():
    from bandscribe.practice import strip as ST

    fr = ST.read_frame(_strip_frame())
    assert fr is not None and fr["shaded"] == 0
    assert [b["cols"] for b in fr["bars"][:2]] == [[[(4, "5"), (5, "6")]] * 4] * 2
    assert fr["bars"][2]["cols"] == [[(4, "5"), (5, "10")]] * 4
    pink, red = ST.masks(_strip_frame())
    gray = ST.gray_of(_strip_frame(), pink, red)
    lines, xs, sp = ST.staff(gray)
    assert ST.slot_numbers(gray, lines, xs, sp) == 15


def test_strip_column_fractions_and_edge():
    from bandscribe.practice import strip as ST

    bar = {"t": 10.0, "end": 12.0, "phases": [0.1, 0.35, 0.6, 0.85], "col_t": [10.0, 10.5, None, 11.9]}
    fr = ST._col_fracs(bar)  # 11.9 is far off the line through the others (a late red at a strip turn)
    assert fr[0] == 0.0 and abs(fr[1] - 0.25) < 0.01 and abs(fr[2] - 0.5) < 0.05 and abs(fr[3] - 0.75) < 0.05
    assert ST.close_right([10, 330, 650], 1000) == [10, 330, 650, 970]
    assert ST.close_right([10, 330, 650, 970], 1000) == [10, 330, 650, 970]
