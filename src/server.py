from __future__ import annotations

import html
import os
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlparse

try:
    from download import OUTPUT_DIR, ROOT_DIR, WORKSPACE_DIR, ensure_directories
    from pipeline import run_pipeline
except ImportError:
    from src.download import OUTPUT_DIR, ROOT_DIR, WORKSPACE_DIR, ensure_directories
    from src.pipeline import run_pipeline

HOST = "127.0.0.1"
PORT = 8000
HTML_PATH = ROOT_DIR / "interface" / "index.html"
JOBS: dict[str, dict] = {}


def _open_in_default_player(file_path: Path) -> None:
    if sys.platform.startswith("win"):
        os.startfile(str(file_path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(file_path)])
    else:
        subprocess.Popen(["xdg-open", str(file_path)])


def _render_library_html() -> str:
    ensure_directories()
    videos = sorted(
        OUTPUT_DIR.glob("*.mp4"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not videos:
        return '<p class="empty-lib">No videos in output/ yet.</p>'

    items: list[str] = ['<div class="library-list">']
    for video in videos:
        size_mb = video.stat().st_size / (1024 * 1024)
        escaped_name = html.escape(video.name)
        items.append(
            f'<form method="POST" action="/open" class="library-item-form">'
            f'<input type="hidden" name="filename" value="{escaped_name}">'
            f'<button type="submit" class="library-item">'
            f'<span class="lib-title">{escaped_name}</span>'
            f'<span class="lib-meta">{size_mb:.1f} MB &bull; Open</span>'
            f"</button>"
            f"</form>"
        )
    items.append("</div>")
    return "".join(items)


def _render_page(status_block: str = "", auto_refresh: bool = False) -> bytes:
    template = HTML_PATH.read_text(encoding="utf-8")
    refresh_tag = '<meta http-equiv="refresh" content="2">' if auto_refresh else ""
    library_html = _render_library_html()
    page = (
        template.replace("{{REFRESH}}", refresh_tag)
        .replace("{{STATUS}}", status_block)
        .replace("{{LIBRARY}}", library_html)
    )
    return page.encode("utf-8")


def _run_pipeline_job(job_id: str, url: str, keep_vocals: bool) -> None:
    def on_progress(message: str) -> None:
        JOBS[job_id]["step"] = message

    try:
        result = run_pipeline(url, keep_vocals=keep_vocals, on_progress=on_progress)
        artist = html.escape(result.artist)
        title = html.escape(result.title)
        vid = html.escape(result.video_id)
        lang = html.escape(result.language)
        source = html.escape(result.source_type)
        filename = html.escape(result.filename)

        JOBS[job_id]["result_html"] = f"""
        <div class="card notice">
          <strong>Ready: {artist} - {title}</strong>
          <div class="badges">
            <span class="badge">ID: {vid}</span>
            <span class="badge">Language: {lang}</span>
            <span class="badge">Lyrics: {source}</span>
            <span class="badge">Lines: {result.lines_count}</span>
          </div>
          <form method="POST" action="/open" style="margin-top: 10px;">
            <input type="hidden" name="filename" value="{filename}">
            <button type="submit" class="primary-btn">Open {filename}</button>
          </form>
        </div>
        """
        JOBS[job_id]["status"] = "done"
    except Exception as exc:
        print(f"Pipeline failed: {exc}")
        JOBS[job_id]["error"] = str(exc)
        JOBS[job_id]["status"] = "error"


class KaraokeHandler(BaseHTTPRequestHandler):
    def _send_html(self, content: bytes, status: int = 200) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)
        except BrokenPipeError:
            pass

    def _redirect(self, location: str) -> None:
        self.send_response(303)
        self.send_header("Location", location)
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        clean_path = unquote(parsed.path)

        if clean_path == "/":
            query = parse_qs(parsed.query)
            job_id = query.get("job", [""])[0]
            opened_file = query.get("opened", [""])[0]
            blocks: list[str] = []
            auto_refresh = False

            if opened_file:
                blocks.append(
                    f'<div class="card notice">Opened <strong>{html.escape(opened_file)}</strong> in default player.</div>'
                )

            if job_id and job_id in JOBS:
                job = JOBS[job_id]
                if job["status"] == "running":
                    step_text = html.escape(job["step"])
                    blocks.append(f'<div class="card status"><strong>Processing...</strong><p>{step_text}</p></div>')
                    auto_refresh = True
                elif job["status"] == "done":
                    blocks.append(job["result_html"])
                else:
                    err_text = html.escape(job.get("error", "Unknown error"))
                    blocks.append(f'<div class="card error">Pipeline failed: {err_text}</div>')

            self._send_html(_render_page("".join(blocks), auto_refresh=auto_refresh))
            return

        if clean_path.startswith("/output/"):
            rel_path = clean_path.removeprefix("/output/")
            file_path = (OUTPUT_DIR / rel_path).resolve()
            if file_path.is_relative_to(OUTPUT_DIR.resolve()) and file_path.is_file():
                data = file_path.read_bytes()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except BrokenPipeError:
                    pass
                return

        if clean_path.startswith("/workspace/"):
            rel_path = clean_path.removeprefix("/workspace/")
            file_path = (WORKSPACE_DIR / rel_path).resolve()
            if file_path.is_relative_to(WORKSPACE_DIR.resolve()) and file_path.is_file():
                content_type = "video/mp4" if file_path.suffix == ".mp4" else "audio/wav"
                data = file_path.read_bytes()
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except BrokenPipeError:
                    pass
                return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8")
        params = parse_qs(raw_body)

        if self.path == "/process":
            url = params.get("url", [""])[0].strip()
            keep_vocals = "keep_vocals" in params

            if not url:
                block = '<div class="card error">Missing YouTube URL</div>'
                self._send_html(_render_page(block), status=400)
                return

            job_id = uuid.uuid4().hex[:8]
            JOBS[job_id] = {
                "status": "running",
                "step": "Starting pipeline...",
                "result_html": "",
                "error": "",
            }

            worker = threading.Thread(
                target=_run_pipeline_job,
                args=(job_id, url, keep_vocals),
                daemon=True,
            )
            worker.start()

            self._redirect(f"/?job={job_id}")
            return

        if self.path == "/open":
            filename = params.get("filename", [""])[0].strip()
            if not filename:
                self._redirect("/")
                return

            file_path = (OUTPUT_DIR / filename).resolve()
            if not file_path.is_relative_to(OUTPUT_DIR.resolve()) or not file_path.is_file():
                block = f'<div class="card error">File not found: {html.escape(filename)}</div>'
                self._send_html(_render_page(block), status=404)
                return

            _open_in_default_player(file_path)
            self._redirect(f"/?opened={quote(file_path.name)}")
            return

        self.send_error(404, "Not found")


if __name__ == "__main__":
    ensure_directories()
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer((HOST, PORT), KaraokeHandler)
    print(f"Server running at http://{HOST}:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Server stopped")
        server.server_close()
