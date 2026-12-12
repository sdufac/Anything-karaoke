from __future__ import annotations

import html
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

try:
    from align import align_lyrics
    from download import OUTPUT_DIR, ROOT_DIR, WORKSPACE_DIR, download_youtube, ensure_directories
    from lyrics import fetch_lyrics
    from separate import separate_audio
except ImportError:
    from src.align import align_lyrics
    from src.download import OUTPUT_DIR, ROOT_DIR, WORKSPACE_DIR, download_youtube, ensure_directories
    from src.lyrics import fetch_lyrics
    from src.separate import separate_audio

HOST = "127.0.0.1"
PORT = 8000
HTML_PATH = ROOT_DIR / "interface" / "index.html"
JOBS: dict[str, dict] = {}


def _render_page(result_block: str = "", auto_refresh: bool = False) -> bytes:
    template = HTML_PATH.read_text(encoding="utf-8")
    refresh_tag = '<meta http-equiv="refresh" content="2">' if auto_refresh else ""
    page = template.replace("{{REFRESH}}", refresh_tag).replace("{{RESULT}}", result_block)
    return page.encode("utf-8")


def _format_lyrics_html(lines: list[dict]) -> str:
    if not lines:
        return "<p>No lyrics aligned</p>"

    rows: list[str] = []
    for line in lines:
        start = f"{line['start']:.2f}s"
        end = f"{line['end']:.2f}s"
        text = html.escape(line["text"])
        word_tokens = [
            f"{html.escape(w['word'])} ({w['start']:.2f}s)"
            for w in line.get("words", [])
        ]
        words_str = html.escape(" | ".join(word_tokens))
        rows.append(
            f'<div class="lyric-line">'
            f'<div><span class="time">[{start} - {end}]</span><strong>{text}</strong></div>'
            f'<div class="words">{words_str}</div>'
            f"</div>"
        )
    return "".join(rows)


def _run_pipeline_job(job_id: str, url: str) -> None:
    try:
        JOBS[job_id]["step"] = "Step 1/4: Downloading audio and video..."
        print(f"Step 1/4: Downloading {url}")
        assets = download_youtube(url)

        JOBS[job_id]["step"] = f"Step 2/4: Separating vocals for {assets.video_id}..."
        print(f"Step 2/4: Separating vocals for {assets.video_id}")
        separate_audio(assets.video_id)

        JOBS[job_id]["step"] = f"Step 3/4: Fetching lyrics for {assets.video_id}..."
        print(f"Step 3/4: Fetching lyrics for {assets.video_id}")
        fetch_lyrics(assets.video_id)

        JOBS[job_id]["step"] = f"Step 4/4: Aligning lyrics for {assets.video_id}..."
        print(f"Step 4/4: Aligning lyrics for {assets.video_id}")
        aligned = align_lyrics(assets.video_id)

        print(f"Pipeline test complete for {assets.video_id}")

        title = html.escape(assets.title)
        artist = html.escape(assets.artist)
        vid = html.escape(assets.video_id)
        lang = html.escape(aligned.language)
        source = html.escape(aligned.source_type)
        lyrics_html = _format_lyrics_html(aligned.lines)

        JOBS[job_id]["result_html"] = f"""
        <div class="card">
          <strong>{artist} - {title}</strong>
          <div class="badges">
            <span class="badge">ID: {vid}</span>
            <span class="badge">Language: {lang}</span>
            <span class="badge">Lyrics source: {source}</span>
            <span class="badge">Lines: {len(aligned.lines)}</span>
          </div>

          <div class="track-label">Vocals (vocals.wav)</div>
          <audio controls src="/workspace/{vid}/vocals.wav"></audio>

          <div class="track-label">Instrumental (instrumental.wav)</div>
          <audio controls src="/workspace/{vid}/instrumental.wav"></audio>

          <div class="track-label">Original audio (source.wav)</div>
          <audio controls src="/workspace/{vid}/source.wav"></audio>

          <div class="track-label">Aligned lyrics</div>
          <div class="lyrics-box">{lyrics_html}</div>

          <div class="track-label">Source video (video.mp4)</div>
          <video controls src="/workspace/{vid}/video.mp4"></video>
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

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        clean_path = unquote(parsed.path)

        if clean_path == "/":
            query = parse_qs(parsed.query)
            job_id = query.get("job", [""])[0]

            if job_id and job_id in JOBS:
                job = JOBS[job_id]
                if job["status"] == "running":
                    step_text = html.escape(job["step"])
                    block = f'<div class="card status"><strong>Processing...</strong><p>{step_text}</p></div>'
                    self._send_html(_render_page(block, auto_refresh=True))
                    return
                if job["status"] == "done":
                    self._send_html(_render_page(job["result_html"]))
                    return
                err_text = html.escape(job.get("error", "Unknown error"))
                block = f'<div class="card error">Pipeline failed: {err_text}</div>'
                self._send_html(_render_page(block), status=500)
                return

            self._send_html(_render_page())
            return

        if clean_path.startswith("/workspace/"):
            rel_path = clean_path.removeprefix("/workspace/")
            file_path = (WORKSPACE_DIR / rel_path).resolve()
            base_dir = WORKSPACE_DIR.resolve()

            if file_path.is_relative_to(base_dir) and file_path.is_file():
                if file_path.suffix == ".mp4":
                    content_type = "video/mp4"
                elif file_path.suffix == ".json":
                    content_type = "application/json; charset=utf-8"
                else:
                    content_type = "audio/wav"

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

        if clean_path.startswith("/output/"):
            rel_path = clean_path.removeprefix("/output/")
            file_path = (OUTPUT_DIR / rel_path).resolve()
            base_dir = OUTPUT_DIR.resolve()

            if file_path.is_relative_to(base_dir) and file_path.is_file():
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

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        if self.path != "/process":
            self.send_error(404, "Not found")
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length).decode("utf-8")
        params = parse_qs(raw_body)
        url = params.get("url", [""])[0].strip()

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

        worker = threading.Thread(target=_run_pipeline_job, args=(job_id, url), daemon=True)
        worker.start()

        self.send_response(303)
        self.send_header("Location", f"/?job={job_id}")
        self.end_headers()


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
