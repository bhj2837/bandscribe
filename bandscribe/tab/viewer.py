"""Local score viewer (DESIGN 10 M3 "원곡에 싱크된 정적 alphaTab 뷰어"): ``bandscribe view <song>``.

A threaded HTTP server bound to 127.0.0.1 only (DESIGN 7.2) serves every song of the jobs folder (mid-term plan 1-7):
- ``/home``              the songs by title (``viewer/home.html``; also ``/`` when the server has no song of its own),
  ``/api/songs``         the same list as JSON,
- ``/s/<job>/...``       one song: every route below, under that prefix (the page asks with relative URLs),
- ``/...``               the routes below for the song ``view`` was started with (its own song, if any):
- ``/``                  the page (``viewer/index.html``; alphaTab in external-media mode follows the recording),
- ``/score.alphatex``    ``export/tab/score.alphatex`` (bar lines synced to the recording by ``\\sync`` points),
- ``/score.gp5``, ``/tab/<track>.txt``   downloads,
- ``/audio``             the job's original input (with HTTP Range, so the browser can seek),
- ``/alphatab/...``      alphaTab 1.8.4's ``dist`` from ``node/node_modules`` (fonts, worker script),
- ``/api/score``         M4a: the (edited) alphaTex, the note map and the edit version in one JSON,
- ``POST /api/cmd``      M4a: one edit (``bandscribe.tab.edits.Session.command``); needs the page's token header,
- ``/static/<file>``     M4b: the page's scripts (``viewer/*.js``: the WebAudio engine, the time-stretch worklet, the
                         piano roll and the part band),
- ``/api/media``         M4b: the mixer's recordings, the router windows, the CQT sources (``viewer_media``),
- ``/media/<id>``        M4b: one recording (original, stem, practice mix; with HTTP Range),
- ``/api/cqt/<id>``      M4b: the constant-Q image of one recording (raw uint8, its header in ``X-Cqt``),
- ``/api/candidates``    M4b: the transcribers' notes the run did not keep (outlined in the roll),
- ``/api/health``        mid-term plan 1-4: the song's health (``bandscribe.tab.health``; rebuilt when the export changed),
- ``/api/view?kind=role|player&players=N&idle=rest|double&unison=duplicate|primary_only``   M7c: a Role or Player
                         view of the (edited) score - alphaTex, note map and the Player view's assignment.
``/alphatab/...`` and ``/static/...`` are shared by all songs. A song's edit session opens on its first request and
stays one per job (the root and ``/s/<job>/`` of the same job share it). With an edit session ``/score.alphatex`` is
the edited score; every edit lands in the job's ``edits.jsonl`` and
the score files of ``export/`` follow it. Every request must carry this server's own Host (DNS rebinding).
Nothing else of the disk is reachable (paths are resolved and must stay inside their root). Workers and fonts
need http(s), which is why this is a server and not a file:// page.
"""

from __future__ import annotations

import html
import json
import logging
import mimetypes
import re
import secrets
import threading
from collections.abc import Mapping, Sequence
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from bandscribe import atomic

VIEWER_DIR = Path(__file__).with_name("viewer")
TEMPLATE = VIEWER_DIR / "index.html"
HOME_TEMPLATE = VIEWER_DIR / "home.html"
_SONG_ROUTE = re.compile(r"^/s/([A-Za-z0-9_-]{1,64})(/.*)?$")
PRACTICE_TEMPLATE = VIEWER_DIR / "practice.html"
_PRACTICE_ROUTE = re.compile(r"^/p/([A-Za-z0-9_-]{1,80})(/.*)?$")
AUDIO_EXTS = (".mp3", ".m4a", ".mp4", ".wav", ".flac", ".ogg", ".opus", ".webm", ".aac")
MIME = {".alphatex": "text/plain; charset=utf-8", ".u8": "application/octet-stream", ".gp5": "application/octet-stream", ".mjs": "text/javascript",
        ".js": "text/javascript", ".woff2": "font/woff2", ".woff": "font/woff", ".sf2": "application/octet-stream",
        ".txt": "text/plain; charset=utf-8", ".mp4": "audio/mp4", ".m4a": "audio/mp4", ".flac": "audio/flac",
        ".wav": "audio/wav", ".mp3": "audio/mpeg"}
_RANGE = re.compile(r"bytes=(\d*)-(\d*)$")
MAX_BODY = 64 * 1024  # an edit command is a few hundred bytes
log = logging.getLogger(__name__)


class ViewerError(RuntimeError):
    """User-facing (Korean) problem of the viewer."""


def job_files(job_dir: Path) -> dict[str, Any]:
    """The files a job's viewer serves (raises ViewerError when the score was never exported)."""
    job_dir = Path(job_dir)
    export = job_dir / "export"
    tex = export / "tab" / "score.alphatex"
    if not tex.is_file():
        raise ViewerError(f"악보가 아직 없습니다: {tex}. 먼저 `bandscribe run {job_dir.name}` 을 실행하세요.")
    inputs = sorted(p for p in (job_dir / "input").glob("source.*") if p.suffix.lower() in AUDIO_EXTS)
    audio = inputs[0] if inputs else job_dir / "input" / "mix_44k_f32.wav"
    meta: dict[str, Any] = {}
    try:
        meta = atomic.read_json(job_dir / "input" / "meta.json")
    except (OSError, ValueError):
        pass
    title = ""
    try:  # the score's own title (hints.title or the file name), so the page and the score agree
        if (export / "score.json").is_file():
            title = str((atomic.read_json(export / "score.json").get("song") or {}).get("title") or "")
    except (OSError, ValueError):
        pass
    title = title or Path(str((meta.get("source") or {}).get("filename") or job_dir.name)).stem
    info = ""
    try:
        tab = atomic.read_json(export / "tab" / "tab.json") if (export / "tab" / "tab.json").is_file() else {}
        tun = tab.get("tuning") or {}
        bits = [f"{ko} {tun[k]['label']}" + (" (지정)" if tun[k].get("user") else "")
                for k, ko in (("guitar", "기타"), ("bass", "베이스")) if isinstance(tun.get(k), dict) and tun[k].get("label")]
        info = " · ".join(bits)
    except (OSError, ValueError):
        pass
    return {"tex": tex, "gp5": export / "tab" / "score.gp5", "tab_dir": export / "tab", "audio": audio,
            "title": title, "info": info}


def _inside(root: Path, rel: str) -> Path | None:
    p = (root / rel).resolve()
    try:
        p.relative_to(root.resolve())
    except ValueError:
        return None
    return p if p.is_file() else None


class _Ctx:
    """What every request for one song shares."""

    def __init__(self, files: Mapping[str, Any], alphatab: Path, session: Any, readonly: str,
                 job_dir: Path | None = None, token: str | None = None) -> None:
        self.files = files
        self.alphatab = alphatab
        self.session = session          # bandscribe.tab.edits.Session, or None (read-only)
        self.readonly = readonly        # why there is no session ("" when editing works)
        self.token = token or secrets.token_urlsafe(18)
        self.job_dir = Path(job_dir) if job_dir is not None else None
        self._media_lock = threading.Lock()
        self._media_key: str | None = None
        self._media: dict[str, Any] = {}

    def media(self) -> dict[str, Any]:
        """Stage dirs and recordings behind the current export (re-read when a newer run replaced it)."""
        from bandscribe.tab import edits as E
        from bandscribe.tab import viewer_media as VM

        key = E.export_score_key(self.job_dir) if self.job_dir is not None else None
        with self._media_lock:
            if key != self._media_key or not self._media:
                dirs = VM.stage_dirs(self.job_dir, key) if self.job_dir is not None else {}
                srcs = (VM.sources(self.job_dir, dirs, VM.original(self.job_dir, Path(self.files["audio"])))
                        if self.job_dir is not None else [])
                self._media_key = key
                self._media = {"dirs": dirs, "sources": {s["id"]: s for s in srcs}, "order": [s["id"] for s in srcs],
                               "candidates": None}
            return self._media

    def candidates(self) -> list[dict[str, Any]]:
        from bandscribe.tab import stage as T
        from bandscribe.tab import viewer_media as VM

        m = self.media()
        if m["candidates"] is None:
            dirs = m["dirs"]
            try:
                kept = T.quant_tracks(dirs) if "notes" in dirs else {}
            except (OSError, ValueError, KeyError):
                kept = {}
            m["candidates"] = VM.candidates(dirs, kept)
        return m["candidates"]


def _open_song(job_dir: Path, alphatab: Path, edit: bool, token: str) -> _Ctx:
    files = job_files(job_dir)
    session, readonly = None, "편집 끔"
    if edit:
        from bandscribe.tab import edits as E

        try:
            session, readonly = E.Session(Path(job_dir)), ""
        except E.EditError as e:
            readonly = str(e)
        except Exception as e:  # noqa: BLE001 - the score can still be viewed
            log.exception("viewer: the edit session of %s did not open", Path(job_dir).name)
            readonly = f"편집 기록을 열지 못했습니다: {e}"
    return _Ctx(files, alphatab, session, readonly, Path(job_dir), token)


def _mmss(s: Any) -> str:
    if not isinstance(s, (int, float)) or s <= 0:
        return "-"
    return f"{int(s // 60)}:{int(s % 60):02d}"


def song_row(job_dir: Path) -> dict[str, Any]:
    """One line of the home page: title, tempo (and whether someone set or kept it), tunings, health, edits."""
    import time

    from bandscribe.jobs import hints as HI
    from bandscribe.tab import health as HL

    job_dir = Path(job_dir)
    files = job_files(job_dir)
    row: dict[str, Any] = {"key": job_dir.name, "title": files["title"], "tuning": files["info"], "url": f"/s/{job_dir.name}/"}
    try:
        meta = atomic.read_json(job_dir / "input" / "meta.json")
    except (OSError, ValueError):
        meta = {}
    row["duration"] = _mmss((meta or {}).get("duration_s"))
    row["updated"] = time.strftime("%m-%d %H:%M", time.localtime(Path(files["tex"]).stat().st_mtime))
    try:
        h = HL.load_health(job_dir)
    except Exception as e:  # noqa: BLE001 - the list still shows the song
        h = {"items": [], "metrics": {}, "error": str(e)}
    warns = [i for i in h.get("items") or [] if i.get("level") == "warn"]
    row["warnings"] = [i.get("title", "") for i in warns]
    row["guitar_removed"] = any(i.get("id") == "guitar_removed" for i in warns)
    m = h.get("metrics") or {}
    bpm = m.get("tempo_bpm")
    confirmed = (HI.read_hints(job_dir).get("hints") or {}).get("tempo_confirmed") is True
    row["tempo"] = f"{float(bpm):.0f}" if isinstance(bpm, (int, float)) else "-"
    row["tempo_state"] = ("정함" if m.get("tempo_by") == "hint" else "확인함" if confirmed
                          else "확인 안 됨" if bpm is not None else "")
    try:
        row["edits"] = sum(1 for ln in (job_dir / "edits.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    except OSError:
        row["edits"] = 0
    return row


def song_keys(jobs_root: Path) -> list[str]:
    """Jobs with an exported score."""
    root = Path(jobs_root)
    if not root.is_dir():
        return []
    return [d.name for d in sorted(root.iterdir()) if d.is_dir() and (d / "export" / "tab" / "score.alphatex").is_file()]


def song_rows(jobs_root: Path) -> list[dict[str, Any]]:
    """``song_row`` of every job with a score, by title (the home page, ``status --songs``)."""
    out = []
    for k in song_keys(jobs_root):
        try:
            out.append(song_row(Path(jobs_root) / k))
        except (OSError, ValueError, ViewerError) as e:
            out.append({"key": k, "title": k, "url": f"/s/{k}/", "error": str(e), "warnings": [],
                        "guitar_removed": False})
    return sorted(out, key=lambda r: (str(r.get("title") or "").casefold(), r["key"]))


class _Library:
    """Every song one server shows: the jobs with an exported score (mid-term plan 1-7)."""

    def __init__(self, jobs_root: Path, alphatab: Path, edit: bool) -> None:
        self.root = Path(jobs_root)
        self.alphatab = alphatab
        self.edit = edit
        self.token = secrets.token_urlsafe(18)
        self._lock = threading.Lock()
        self._songs: dict[str, _Ctx] = {}

    def song(self, key: str) -> _Ctx | None:
        """The song of job ``key`` (opened once; None when there is no such job or it has no score)."""
        d = self.root / key
        if not d.is_dir() or d.resolve().parent != self.root.resolve():
            return None
        with self._lock:
            ctx = self._songs.get(key)
            if ctx is None:
                try:
                    ctx = _open_song(d, self.alphatab, self.edit, self.token)
                except ViewerError:
                    return None
                self._songs[key] = ctx
            return ctx

    def rows(self) -> list[dict[str, Any]]:
        return song_rows(self.root)

    def sessions(self) -> list[Any]:
        with self._lock:
            return [c.session for c in self._songs.values() if c.session is not None]


def _home_table(rows: list[dict[str, Any]]) -> str:
    esc = html.escape
    head = ("<tr><th>제목</th><th>템포</th><th>튜닝</th><th>점검</th><th>길이</th><th>편집</th><th>마지막 실행</th></tr>")
    body = []
    for r in rows:
        if r.get("error"):
            body.append(f'<tr><td><span class="key">{esc(r["key"])}</span></td><td colspan="6" class="warn">'
                        f'{esc(r["error"])}</td></tr>')
            continue
        state = r.get("tempo_state") or ""
        tempo = esc(r.get("tempo") or "-") + (f' <span class="{"warn" if state == "확인 안 됨" else "muted"}">'
                                              f'{esc(state)}</span>' if state else "")
        w = r.get("warnings") or []
        check = (f'<span class="warn" title="{esc(" / ".join(w))}">⚠ {len(w)}</span>' if w else '<span class="muted">-</span>')
        edits = f'<span class="chip">{r["edits"]}</span>' if r.get("edits") else '<span class="muted">-</span>'
        body.append(f'<tr><td><a class="song" href="{esc(r["url"])}">{esc(r["title"])}</a><br>'
                    f'<span class="key">{esc(r["key"])}</span></td><td class="num">{tempo}</td>'
                    f'<td>{esc(r.get("tuning") or "-")}</td><td>{check}</td><td class="num">{esc(r.get("duration") or "-")}</td>'
                    f'<td class="num">{edits}</td><td class="num">{esc(r.get("updated") or "-")}</td></tr>')
    return f'<div class="wrap"><table>{head}{"".join(body)}</table></div>'


def home_page(rows: list[dict[str, Any]]) -> str:
    songs = [r for r in rows if not r.get("guitar_removed")]
    removed = [r for r in rows if r.get("guitar_removed")]
    if not rows:
        sections = '<p>아직 악보가 있는 곡이 없습니다. 먼저 <code>bandscribe run &lt;파일&gt;</code> 을 실행하세요.</p>'
    else:
        sections = _home_table(songs) if songs else ""
        if removed:
            sections += ("<h2>기타가 빠진 음원 (참고용)</h2><p class=\"note\">분리된 기타가 거의 들리지 않아 기타를 뺀 반주로 보입니다. "
                         "탭 전체를 믿기 어렵습니다.</p>" + _home_table(removed))
    summary = f"{len(songs)}곡" + (f" (기타가 빠진 음원 {len(removed)}개 따로)" if removed else "") + "."
    page = HOME_TEMPLATE.read_text(encoding="utf-8")
    return page.replace("{{SUMMARY}}", html.escape(summary)).replace("{{SECTIONS}}", sections)


def _practice_row(meta: Mapping[str, Any]) -> dict[str, Any]:
    return {"id": meta["id"], "title": meta.get("title", meta["id"]), "bars": meta.get("bars"),
            "sources": [v.get("label", k) for k, v in (meta.get("sources") or {}).items()],
            "quality": meta.get("quality")}


def practice_home(songs: Sequence[Mapping[str, Any]]) -> str:
    """``/practice``: the practice songs (``bandscribe practice add``)."""
    rows = "".join(
        f'<tr><td><a href="/p/{html.escape(s["id"])}/">{html.escape(s["title"])}</a></td><td>{s["bars"]}</td>'
        f'<td>{html.escape(" · ".join(s["sources"]))}</td><td>{html.escape(str(s["quality"] or ""))}</td></tr>'
        for s in songs)
    body = (f"<table><thead><tr><th>곡</th><th>마디</th><th>소리</th><th>탭 판정</th></tr></thead><tbody>{rows}"
            "</tbody></table>") if songs else "<p>연습 곡이 없습니다. <code>bandscribe practice add &lt;영상&gt;</code> 으로 만드세요.</p>"
    return ("<!doctype html><html lang='ko'><head><meta charset='utf-8'><title>연습 곡</title>"
            "<meta name='viewport' content='width=device-width, initial-scale=1'>"
            "<style>:root{--bg:#fafafa;--fg:#222;--line:#ddd;--link:#1a5fb4}"
            "@media (prefers-color-scheme: dark){:root{--bg:#1b1b1b;--fg:#ddd;--line:#444;--link:#8ab4f8}}"
            "body{font:15px system-ui,sans-serif;background:var(--bg);color:var(--fg);margin:24px}"
            "a{color:var(--link)}table{border-collapse:collapse}td,th{padding:6px 12px;border-bottom:1px solid var(--line);"
            "text-align:left}</style></head><body><p><a href='/home'>← 악보 곡 목록</a></p><h1>연습 곡</h1>"
            f"{body}</body></html>")


class _Handler(BaseHTTPRequestHandler):
    server_version = "bandscribe-viewer"

    def __init__(self, *args: Any, lib: _Library, default: str | None, **kw: Any) -> None:
        self.lib = lib
        self.default = default          # the job key `view` was started with (served at the root too)
        self.ctx: _Ctx | None = None
        self.files: Mapping[str, Any] = {}
        self.alphatab = lib.alphatab
        super().__init__(*args, **kw)

    def _song(self, route: str) -> tuple[_Ctx | None, str]:
        """(the song, its route) for ``/s/<job>/<route>``, else the server's own song at the root."""
        m = _SONG_ROUTE.match(route)
        if m:
            return self.lib.song(m.group(1)), m.group(2) or ""
        return (self.lib.song(self.default) if self.default else None), route

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        pass

    def _host_ok(self) -> bool:
        """Only this server's own address (a page elsewhere that re-points a host name at 127.0.0.1 is refused)."""
        port = self.server.server_address[1]
        return (self.headers.get("Host") or "").strip().lower() in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send_bytes(self, data: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        if ctype.startswith("text/html"):  # no other site may frame the editor and steer its keys
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj: Any, status: int = 200) -> None:
        self._send_bytes(json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

    def _send_file(self, path: Path, ctype: str | None = None) -> None:
        ctype = ctype or MIME.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        size = path.stat().st_size
        start, end = 0, size - 1
        m = _RANGE.match(self.headers.get("Range", "") or "")
        partial_req = bool(m and (m.group(1) or m.group(2)))
        if partial_req:
            a, b = m.group(1), m.group(2)
            if a:
                start, end = int(a), int(b) if b else size - 1
            else:  # suffix range: the last N bytes
                start, end = max(0, size - int(b)), size - 1
            if start >= size or end < start:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            end = min(end, size - 1)
        self.send_response(206 if partial_req else 200)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if partial_req:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return  # the browser cancelled (seek)
                left -= len(chunk)

    def _practice(self, sid: str, sub: str) -> None:
        """``/p/<id>/...``: a practice song (``bandscribe.practice``): the page, its meta (no disk paths), the score
        and its sounds (with HTTP Range). A sound must lie inside the data folder."""
        from bandscribe import paths
        from bandscribe.practice import build as PB

        meta_p = _inside(PB.root(), f"{sid}/meta.json")
        if meta_p is None:
            return self.send_error(404)
        d = meta_p.parent
        if sub == "":
            self.send_response(301)
            self.send_header("Location", urlsplit(self.path).path + "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if sub in ("/", "/index.html"):
            page = PRACTICE_TEMPLATE.read_text(encoding="utf-8").replace("{{TITLE}}", html.escape(meta.get("title", sid)))
            return self._send_bytes(page.encode("utf-8"), "text/html; charset=utf-8")
        if sub == "/meta.json":
            pub = dict(meta)
            pub["sources"] = {k: {kk: vv for kk, vv in v.items() if kk != "file"} for k, v in meta["sources"].items()}
            return self._json(pub)
        if sub == "/score.alphatex":
            return self._send_file(d / "score.alphatex")
        if sub.startswith("/audio/"):
            src = meta["sources"].get(sub[len("/audio/"):])
            if src:
                f = Path(src["file"]).resolve()
                data_root = Path(paths.DATA).resolve()
                if f.is_file() and (f == data_root or data_root in f.parents):
                    return self._send_file(f)
        return self.send_error(404)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if not self._host_ok():
            return self.send_error(403)
        route = unquote(urlsplit(self.path).path)
        if route == "/home" or (route in ("/", "/index.html") and not self.default):
            return self._send_bytes(home_page(self.lib.rows()).encode("utf-8"), "text/html; charset=utf-8")
        if route == "/api/songs":
            return self._json({"songs": self.lib.rows()})
        if route.startswith("/alphatab/"):
            p = _inside(self.alphatab, route[len("/alphatab/"):])
            return self._send_file(p) if p else self.send_error(404)
        if route.startswith("/static/") and route.endswith(".js"):
            p = _inside(VIEWER_DIR, route[len("/static/"):])
            return self._send_file(p) if p else self.send_error(404)
        if route in ("/practice", "/api/practice"):
            from bandscribe.practice import build as PB

            songs = [_practice_row(m) for m in PB.list_songs()]
            if route == "/api/practice":
                return self._json({"songs": songs})
            return self._send_bytes(practice_home(songs).encode("utf-8"), "text/html; charset=utf-8")
        pm = _PRACTICE_ROUTE.match(route)
        if pm:
            return self._practice(pm.group(1), pm.group(2) or "")
        ctx, route = self._song(route)
        if ctx is None:
            return self.send_error(404)
        if route == "":  # /s/<job> -> /s/<job>/ (the page's relative URLs need the slash)
            self.send_response(301)
            self.send_header("Location", urlsplit(self.path).path + "/")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        self.ctx, self.files = ctx, ctx.files
        f = self.files
        s = self.ctx.session
        if route in ("/", "/index.html"):
            page = TEMPLATE.read_text(encoding="utf-8").replace("{{TITLE}}", html.escape(f["title"]))
            page = page.replace("{{INFO}}", html.escape(f["info"])).replace("{{TOKEN}}", self.ctx.token)
            return self._send_bytes(page.encode("utf-8"), "text/html; charset=utf-8")
        if route == "/api/score":
            if s is None:
                return self._json({"readonly": self.ctx.readonly, "version": 0, "map": None,
                                   "tex": Path(f["tex"]).read_text(encoding="utf-8")})
            return self._json({"readonly": "", **s.snapshot()})
        if route == "/score.alphatex":
            if s is not None:
                return self._send_bytes(s.snapshot()["tex"].encode("utf-8"), MIME[".alphatex"])
            return self._send_file(f["tex"])
        if route == "/score.gp5" and Path(f["gp5"]).is_file():
            return self._send_file(f["gp5"])
        if route == "/audio" and Path(f["audio"]).is_file():
            return self._send_file(f["audio"])
        if route.startswith("/tab/") and route.endswith(".txt"):
            p = _inside(Path(f["tab_dir"]), route[len("/tab/"):])
            if p:
                return self._send_file(p)
        if route == "/api/media":
            return self._json(self._media_doc())
        if route.startswith("/media/"):
            src = self.ctx.media()["sources"].get(route[len("/media/"):])
            if src and Path(src["file"]).is_file():
                return self._send_file(Path(src["file"]))
        if route.startswith("/api/cqt/"):
            return self._cqt(route[len("/api/cqt/"):])
        if route == "/api/candidates":
            return self._json({"notes": self.ctx.candidates()})
        if route == "/api/health":
            from bandscribe.tab import health as HL

            if self.ctx.job_dir is None:
                return self._json({"items": [], "summary": {"warn": 0, "info": 0}})
            try:
                return self._json(HL.load_health(self.ctx.job_dir))
            except Exception as e:  # noqa: BLE001 - the page works without it
                return self._json({"items": [], "summary": {"warn": 0, "info": 0}, "error": str(e)})
        if route == "/api/view":
            return self._view(urlsplit(self.path).query)
        self.send_error(404)

    def _media_doc(self) -> dict[str, Any]:
        from bandscribe.tab import viewer_media as VM

        m = self.ctx.media()
        srcs = [{k: v for k, v in m["sources"][i].items() if k != "file"} for i in m["order"]]
        return {"sources": srcs, "router": VM.router_windows(m["dirs"]),
                "cqt_default": next((i for i in ("stem_guitar", "mix") if i in m["sources"]), None)}

    def _view(self, query: str) -> None:
        from urllib.parse import parse_qs

        from bandscribe.tab import edits as E

        s = self.ctx.session
        if s is None:
            return self._json({"error": f"이 악보는 편집 세션이 없어 보기를 바꿀 수 없습니다: {self.ctx.readonly}"}, 409)
        q = {k: v[-1] for k, v in parse_qs(query).items()}
        kind = q.get("kind", "player")
        if kind not in ("role", "player"):
            return self._json({"error": "보기는 role 또는 player 입니다"}, 400)
        try:
            settings = {"players": max(1, min(4, int(q.get("players", 2)))), "idle_policy": q.get("idle", "rest"),
                        "unison_policy": q.get("unison", "duplicate")}
            return self._json({"readonly": "", **s.view(kind, settings)})
        except (ValueError, E.EditError) as e:
            return self._json({"error": str(e)}, 400)

    def _cqt(self, sid: str) -> None:
        from bandscribe.tab import viewer_media as VM

        src = self.ctx.media()["sources"].get(sid)
        if not src:
            return self._json({"error": "없는 소스입니다"}, 404)
        try:
            data, head = VM.cqt(self.ctx.job_dir, src)
        except VM.MediaError as e:
            return self._json({"error": str(e)}, 500)
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Cqt", json.dumps(head))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        """``/api/cmd``: one edit command from the page (JSON). Needs this server's token in ``X-Bandscribe-Token``
        (a page from another origin cannot send that header) and the server's own Host."""
        from bandscribe.tab import edits as E

        if not self._host_ok():
            return self._json({"error": "허용되지 않은 주소입니다"}, 403)
        ctx, route = self._song(unquote(urlsplit(self.path).path))
        if ctx is None or route != "/api/cmd":
            return self._json({"error": "없는 경로입니다"}, 404)
        if not secrets.compare_digest(self.headers.get("X-Bandscribe-Token") or "", self.lib.token):
            return self._json({"error": "편집 권한이 없습니다(페이지를 새로 고치세요)"}, 403)
        self.ctx, self.files = ctx, ctx.files
        s = self.ctx.session
        if s is None:
            return self._json({"error": f"이 악보는 편집할 수 없습니다: {self.ctx.readonly}"}, 409)
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if not 0 < n <= MAX_BODY:
            return self._json({"error": "요청 크기가 맞지 않습니다"}, 413)
        try:
            cmd = json.loads(self.rfile.read(n).decode("utf-8"))
            if not isinstance(cmd, dict):
                raise ValueError("not an object")
        except ValueError:
            return self._json({"error": "요청을 읽지 못했습니다"}, 400)
        try:
            return self._json(s.command(cmd))
        except E.StaleVersion as e:
            return self._json({"error": str(e), "stale": True}, 409)
        except E.EditError as e:
            return self._json({"error": str(e)}, 400)
        except Exception as e:  # noqa: BLE001 - the page shows it; the server keeps running
            log.exception("viewer: command %s failed", cmd.get("cmd"))
            return self._json({"error": f"편집을 처리하지 못했습니다: {e}"}, 500)


def serve(job_dir: Path | None, *, port: int = 0, alphatab: Path | None = None, edit: bool = True,
          jobs_root: Path | None = None) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start the viewer server on 127.0.0.1 in a daemon thread; returns (server, thread). It shows every song of
    ``jobs_root`` (default: ``job_dir``'s folder, else ``paths.JOBS``); ``job_dir`` (optional) is also served at the
    root. With ``edit`` the pages can edit their scores (``bandscribe.tab.edits``); ``httpd.session`` is the root
    song's session (None: read-only, and ``httpd.readonly`` says why), ``httpd.sessions()`` every opened one."""
    from bandscribe.eval import node

    at = Path(alphatab or node.alphatab_dir() / "dist")
    if job_dir is not None:
        job_files(job_dir)  # the score must exist (Korean ViewerError), before the alphaTab check as before
    if not (at / "alphaTab.min.js").is_file():
        raise ViewerError(f"alphaTab 이 없습니다: {at} (node 폴더에서 npm ci)")
    if jobs_root is None:
        from bandscribe import paths

        jobs_root = Path(job_dir).parent if job_dir is not None else paths.JOBS
    lib = _Library(Path(jobs_root), at, edit)
    default = None
    if job_dir is not None:
        if Path(job_dir).resolve().parent != Path(jobs_root).resolve():
            raise ViewerError(f"작업 폴더가 {jobs_root} 안에 있어야 합니다: {job_dir}")
        default = Path(job_dir).name
        ctx = lib.song(default)
        if ctx is None:
            raise ViewerError(f"악보를 열지 못했습니다: {job_dir}")
    httpd = ThreadingHTTPServer(("127.0.0.1", int(port)), partial(_Handler, lib=lib, default=default))
    httpd.session = ctx.session if default else None  # type: ignore[attr-defined]
    httpd.readonly = ctx.readonly if default else ""  # type: ignore[attr-defined]
    httpd.sessions = lib.sessions  # type: ignore[attr-defined]
    httpd.library = lib  # type: ignore[attr-defined]
    t = threading.Thread(target=httpd.serve_forever, name="bandscribe-viewer", daemon=True)
    t.start()
    return httpd, t
