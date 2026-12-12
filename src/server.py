from __future__ import annotations

import html
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote

try:
    from download import OUTPUT_DIR, ROOT_DIR, WORKSPACE_DIR, download_youtube, ensure_directories
except ImportError:
    from src.download import OUTPUT_DIR, ROOT_DIR, WORKSPACE_DIR, download_youtube, ensure_directories

HOST = "127.0.0.1"
PORT = 8000
HTML_PATH = ROOT_DIR / "interface" / "index.html"


def _render_page(result_block: str = "") -> bytes:
    template = HTML_PATH.read_text(encoding="utf-8")
    return template.replace("{{RESULT}}", result_block).encode("utf-8")


class KaraokeHandler(BaseHTTPRequestHandler):
    def _send_html(self, content: bytes, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        clean_path = unquote(self.path.split("?", 1)[0])

        if clean_path == "/":
            self._send_html(_render_page())
            return

        if clean_path.startswith("/workspace/"):
            rel_path = clean_path.removeprefix("/workspace/")
            file_path = (WORKSPACE_DIR / rel_path).resolve()
            base_dir = WORKSPACE_DIR.resolve()

            if file_path.is_relative_to(base_dir) and file_path.is_file():
                content_type = "video/mp4" if file_path.suffix == ".mp4" else "audio/wav"
                data = file_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        if clean_path.startswith("/output/"):
            rel_path = clean_path.removeprefix("/output/")
            file_path = (OUTPUT_DIR / rel_path).resolve()
            base_dir = OUTPUT_DIR.resolve()

            if file_path.is_relative_to(base_dir) and file_path.is_file():
                data = file_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

        self.send_error(404, "Not found")

    def do_POST(self) -> None:
        if self.path != "/download":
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

        try:
            print(f"Downloading: {url}")
            assets = download_youtube(url)
            title = html.escape(assets.title)
            artist = html.escape(assets.artist)
            vid = html.escape(assets.video_id)

            block = f"""
            <div class="card">
              <strong>Download complete</strong>
              <p>{artist} - {title}</p>
              <p>Audio: {html.escape(assets.audio_path)}</p>
              <p>Video: {html.escape(assets.video_path)}</p>
              <audio controls src="/workspace/{vid}/source.wav"></audio>
              <video controls src="/workspace/{vid}/video.mp4"></video>
            </div>
            """
            self._send_html(_render_page(block))
        except Exception as exc:
            print(f"Download error: {exc}")
            block = f'<div class="card error">Download failed: {html.escape(str(exc))}</div>'
            self._send_html(_render_page(block), status=500)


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
