"""``bandscribe practice``: tab-video tabs to play along (``bandscribe.practice``; the viewer's ``/practice`` page)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape

def _fail(msg: str, code: int = 1) -> None:
    Console(stderr=True, highlight=False).print(f"[bold red]오류:[/] {msg}", soft_wrap=True)
    raise typer.Exit(code)


def _find_read(source: str, strings: int) -> Path:
    """A read JSON from a path, a video id or a YouTube URL (``data/eval/tabvid/read/<id>_n<strings>.json``)."""
    p = Path(source)
    if p.suffix == ".json" and p.is_file():
        return p
    from bandscribe.tabvid import fetch as F

    vid = F.video_id(source) or source
    cand = F.root() / "read" / f"{vid}_n{strings}.json"
    if cand.is_file():
        return cand
    _fail(f"'{escape(source)}' 의 탭을 아직 읽지 않았습니다. 먼저: bandscribe tabvid read {escape(source)} -n {strings}")
    raise AssertionError


def _find_job(key: str) -> str:
    from bandscribe import paths

    jobs = Path(paths.JOBS)
    if (jobs / key).is_dir():
        return key
    hits = [d.name for d in jobs.iterdir() if d.is_dir() and d.name.startswith(key)] if jobs.is_dir() else []
    if len(hits) == 1:
        return hits[0]
    _fail(f"작업 '{escape(key)}' 을 " + ("찾지 못했습니다." if not hits else f"하나로 못 정했습니다: {', '.join(hits)}"))
    raise AssertionError


def _clean_title(title: str) -> str:
    import re

    t = re.sub(r"[【\[][^】\]]*(TAB|Tab|tab)[^】\]]*[】\]]", "", title)  # 【TAB】, 【TAB譜】, [TAB]
    t = re.sub(r"[【\[][^】\]]*(Cover|cover|COVER)[^】\]]*[】\]]", "", t)
    t = re.sub(r"(ギター|ベース)?\s*弾いてみた|(Guitar|Bass)\s+(Cover|Playthrough)", "", t, flags=re.I)
    return " ".join(t.split()) or title


def _strip_read(source: str, strings: int, overrides: list[str] | None, out: Console) -> None:
    """Read a tab-strip video with ``practice.strip`` into ``tabvid read`` files (``timing: exact``)."""
    import time as _time

    from bandscribe import config
    from bandscribe.practice import strip as ST
    from bandscribe.tabvid import fetch as F

    vid = F.video_id(source) or source
    vdir = F.root() / "videos"
    video = next((q for q in sorted(vdir.glob(f"{vid}.*")) if q.suffix.lower() in (".mp4", ".webm", ".mkv")), None)         if vdir.is_dir() else None
    if video is None:
        out.print("영상을 받습니다 …")
        video = F.download(vid, config.load_config(overrides=overrides or ()))
    out.print("탭 띠를 읽습니다 (분홍 마디로 순서, 빨간 음으로 시각; 몇 분 걸림) …")
    t0 = _time.time()
    res = ST.read_video(video)
    if not res["bars"]:
        _fail("탭 띠를 찾지 못했습니다 (분홍으로 칠한 마디가 없음).")
    ST.write_read(res, vid, F.root() / "read", strings)
    timed = sum(c is not None for b in res["bars"] for c in b["col_t"])
    cols = sum(len(b["cols"]) for b in res["bars"])
    low = sum(b["agree"] < 0.5 for b in res["bars"])
    out.print(f"탭 띠: {len(res['bars'])}마디 · 음 묶음 {cols}개 중 빨간 음으로 시각 {timed}개 · 판독 갈린 마디 {low}개 "
              f"({_time.time() - t0:.0f}초)")


def add_cmd(
    source: Annotated[str, typer.Argument(help="tabvid read 결과 JSON, 영상 id 또는 YouTube 주소", show_default=False)],
    track: Annotated[int, typer.Option("--track", "-t", help="영상 안의 탭 트랙(1부터)")] = 1,
    strings: Annotated[int, typer.Option("--strings", "-n", help="줄 수(기타 6, 베이스 4·5)")] = 6,
    job: Annotated[str | None, typer.Option("--job", help="원곡 작업 키(앞부분만 써도 됨). 안 주면 이미 맞춰 둔 원곡을 쓴다")] = None,
    tuning: Annotated[str | None, typer.Option("--tuning", help='튜닝: "E A D G B E", "-1"(반음 내림) 등. 기본 표준')] = None,
    title: Annotated[str | None, typer.Option("--title", help="곡 이름(기본: 영상 제목)")] = None,
    no_song: Annotated[bool, typer.Option("--no-song", help="원곡 없이 영상 소리만")] = False,
    strip: Annotated[bool, typer.Option("--strip", help="탭 띠 영상(연주 영상 아래 얇은 탭 띠, 분홍 마디·빨간 음)을 전용 판독기로 읽는다")] = False,
    config_overrides: Annotated[list[str] | None, typer.Option("--set", help="설정 덮어쓰기 key=value")] = None,
) -> None:
    from bandscribe import config, paths
    from bandscribe.practice import build as B
    from bandscribe.tabvid import fetch as F

    out = Console(highlight=False)
    if strip:
        _strip_read(source, strings, config_overrides, out)
    read = _find_read(source, strings)
    vid = read.name.rsplit("_n", 1)[0]
    doc = json.loads(read.read_text(encoding="utf-8"))
    try:
        tun = B.parse_tuning(tuning, int(doc.get("strings") or strings))
    except B.PracticeError as e:
        _fail(str(e))

    video_audio = F.find_audio(vid)
    if video_audio is None:
        out.print("영상 소리를 받습니다 …")
        try:
            video_audio = F.download_audio(vid, config.load_config(overrides=config_overrides or ()))
        except Exception as e:  # noqa: BLE001 - shown in Korean
            out.print(f"[yellow]경고:[/] 영상 소리를 받지 못했습니다({escape(str(e))}). 원곡으로만 연습합니다.")
            video_audio = None

    alignment, song_audio, job_key = None, None, None
    if not no_song:
        if job:
            job_key = _find_job(job)
        else:
            have = read.with_name(f"{read.stem}_t{track}.align.json")
            if have.is_file():
                job_key = json.loads(have.read_text(encoding="utf-8")).get("job")
        if job_key:
            song_audio = Path(paths.JOBS) / job_key / "input" / "mix_44k_f32.wav"
            if not song_audio.is_file():
                out.print(f"[yellow]경고:[/] 원곡 소리가 없습니다: {escape(str(song_audio))}")
                song_audio = None
            else:
                out.print("원곡과 영상 소리를 맞춥니다 …")
                from bandscribe.commands.tabvid import _alignment

                alignment = _alignment(read, doc, track, job_key, config_overrides)
                out.print(f"맞추기: {alignment.get('verdict')} · 유사도 {alignment.get('similarity')} · "
                          f"빠르기 비 {alignment.get('rate')}")
        else:
            out.print("[dim]원곡: 없음 (--job 으로 원곡 작업을 주면 원곡에 맞춰서도 들을 수 있습니다)[/]")

    name = title or _clean_title(F.title(vid) or "") or vid
    vdir = F.root() / "videos"
    video_file = next((q for q in sorted(vdir.glob(f"{vid}.*")) if q.suffix.lower() in (".mp4", ".webm", ".mkv")),
                      None) if vdir.is_dir() else None
    if video_file is not None and doc.get("timing") != "exact":
        out.print("영상의 재생 커서를 따라갑니다 … (처음 한 번, 1분쯤)")
    try:
        meta = B.build(read, track, video_audio=video_audio, song_audio=song_audio, alignment=alignment,
                       tuning=tun, title=name, job=job_key, video_file=video_file)
    except B.PracticeError as e:
        _fail(str(e))
    srcs = " · ".join(s["label"] for s in meta["sources"].values())
    out.print(f"[bold green]연습 곡 만듦:[/] {escape(meta['title'])} ({meta['bars']}마디, 소리: {srcs})")
    tm = meta.get("timing") or {}
    mp = tm.get("map") or {}
    if mp.get("by") == "onset":
        lo, hi = mp["offset_range_s"]
        out.print(f"  원곡 ↔ 영상 소리: 원곡이 {mp['offset_s']:+.2f}초 (구간별 {lo:+.2f} ~ {hi:+.2f}, "
                  f"{mp['windows_used']}/{mp['windows']}창)")
    elif mp.get("by") == "dtw":
        out.print("  [yellow]원곡 ↔ 영상 소리: 어택이 맞지 않아 대략적인 정렬(DTW)을 씁니다 — 싱크가 덜 맞을 수 있습니다[/]")
    cu = tm.get("cursor") or {}
    if cu and not cu.get("why"):
        mt = tm.get("meter_from_cursor") or []
        src_name = "탭 띠의 분홍 마디 · 빨간 음" if cu.get("by") == "strip" else "영상의 재생 커서"
        out.print(f"  마디 시각: [bold]{src_name}[/]에서 ({cu['bars_seen']}마디, 프레임 {cu['samples']}장, "
                  f"마디 길이 {cu['bar_s']}초" + (f", 박자 고침 {', '.join(f'{b}마디 {n}/4' for b, n in mt)}" if mt else "")
                  + f") · 탭 판정 {meta['quality']}")
    elif cu.get("why"):
        out.print(f"  [dim]재생 커서: 쓰지 않음 ({escape(str(cu['why']))})[/]")
    bl = tm.get("bar_lines") or {}
    if bl.get("paired") and not bl.get("why"):
        out.print(f"  마디선: 원곡 마디선에 붙임 ({bl['paired']}/{bl['bars']}마디, 붙이기 전 차이 중앙값 {bl['median_gap_s']}초)")
    elif bl.get("why"):
        out.print(f"  [dim]마디선: 원곡 마디선에 붙이지 않음 ({escape(str(bl['why']))})[/]")
    ref = {"song": "원곡", "video": "영상 소리"}.get(tm.get("ref"), "없음")
    if not (cu and not cu.get("why")):
        out.print(f"  마디 시각: 쪽 시각 + {ref} 기준 지연 {meta['lead_s']:+.2f}초 (음높이 {tm.get('coarse_s', 0):+.2f} / "
                  f"어택 {tm.get('fine_s', 0):+.2f}) · 탭 판정 {meta['quality']}")
    out.print(f"  열기: bandscribe practice open {meta['id']}")


def list_cmd() -> None:
    from bandscribe.practice import build as B

    out = Console(highlight=False)
    songs = B.list_songs()
    if not songs:
        out.print("연습 곡이 없습니다. bandscribe practice add <영상> 으로 만드세요.")
        return
    for m in songs:
        out.print(f"{m['id']}  {escape(m['title'])}  ({m['bars']}마디, {' · '.join(s['label'] for s in m['sources'].values())})")


def open_cmd(
    song: Annotated[str | None, typer.Argument(help="연습 곡 id(앞부분만 써도 됨). 안 주면 목록", show_default=False)] = None,
    port: Annotated[int, typer.Option("--port", help="포트(0 = 빈 포트 자동)")] = 0,
    open_browser: Annotated[bool, typer.Option("--open/--no-open", help="브라우저를 연다")] = True,
) -> None:
    from bandscribe import paths
    from bandscribe.practice import build as B
    from bandscribe.tab import viewer

    out = Console(highlight=False)
    sid = None
    if song:
        hits = [m["id"] for m in B.list_songs() if m["id"].startswith(song)]
        if len(hits) != 1:
            _fail(f"연습 곡 '{escape(song)}' 을 " + ("찾지 못했습니다." if not hits else f"하나로 못 정했습니다: {', '.join(hits)}"))
        sid = hits[0]
    try:
        httpd, _t = viewer.serve(None, port=port, edit=False, jobs_root=paths.JOBS)
    except (viewer.ViewerError, OSError) as e:
        _fail(escape(str(e)))
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    url = f"{base}/p/{sid}/" if sid else f"{base}/practice"
    out.print(f"연습: {url}  (이 컴퓨터에서만 열림, 끝내려면 Ctrl+C)")
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()


def register(root: typer.Typer) -> None:
    app = typer.Typer(help="탭 영상에서 읽은 탭을 영상 소리나 원곡에 맞춰 재생하며 연습한다.", no_args_is_help=True)
    app.command("add", help="탭 영상에서 읽은 탭(tabvid read)으로 연습 곡을 만든다: 영상 소리 + (있으면) 원곡에 맞춘다.")(add_cmd)
    app.command("list", help="연습 곡 목록")(list_cmd)
    app.command("open", help="연습 페이지를 브라우저로 연다(탭 재생 · 속도 · 소리 고르기).")(open_cmd)
    root.add_typer(app, name="practice")
