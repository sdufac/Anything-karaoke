from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import static_ffmpeg
import yt_dlp

ROOT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = ROOT_DIR / "workspace"
OUTPUT_DIR = ROOT_DIR / "output"


@dataclass
class TrackAssets:
    video_id: str
    url: str
    title: str
    artist: str
    duration: Optional[int]
    audio_path: str
    video_path: str


def ensure_directories() -> None:
    WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _ensure_binaries() -> None:
    static_ffmpeg.add_paths(weak=True)


def _parse_artist_and_title(info: dict) -> tuple[str, str]:
    if info.get("artist") and info.get("track"):
        return info["artist"].strip(), info["track"].strip()

    raw_title = info.get("title", "Unknown")
    cleaned = re.sub(
        r"\s*[\(\[](?:official\s*(?:music\s*)?video|clip\s*officiel|official\s*audio|lyrics?|paroles|hd|4k)[\)\]]",
        "",
        raw_title,
        flags=re.IGNORECASE,
    ).strip()

    if " - " in cleaned:
        artist, title = cleaned.split(" - ", 1)
        return artist.strip(), title.strip()

    uploader = re.sub(r"\s*-\s*Topic$", "", info.get("uploader", "")).strip()
    return uploader, cleaned


def _download_audio_wav(url: str, track_dir: Path) -> Path:
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(track_dir / "source.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],
        "postprocessor_args": ["-ar", "44100", "-ac", "2"],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    wav_path = track_dir / "source.wav"
    if not wav_path.exists():
        raise FileNotFoundError("Audio extraction failed")
    return wav_path


def _download_video_mp4(url: str, track_dir: Path) -> Path:
    opts = {
        "format": "bestvideo[height<=1080][ext=mp4]/bestvideo[height<=1080]/best[height<=1080]",
        "outtmpl": str(track_dir / "video.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    video_path = track_dir / "video.mp4"
    if not video_path.exists():
        raise FileNotFoundError("Video download failed")
    return video_path


def download_youtube(url: str, workspace: Path = WORKSPACE_DIR) -> TrackAssets:
    ensure_directories()
    _ensure_binaries()

    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "noplaylist": True}) as ydl:
        info = ydl.extract_info(url, download=False)

    video_id = info["id"]
    track_dir = workspace / video_id
    meta_file = track_dir / "metadata.json"

    if meta_file.exists():
        cached = TrackAssets(**json.loads(meta_file.read_text(encoding="utf-8")))
        if Path(cached.audio_path).exists() and Path(cached.video_path).exists():
            return cached

    track_dir.mkdir(parents=True, exist_ok=True)
    artist, title = _parse_artist_and_title(info)

    audio_path = _download_audio_wav(url, track_dir)
    video_path = _download_video_mp4(url, track_dir)

    assets = TrackAssets(
        video_id=video_id,
        url=url,
        title=title,
        artist=artist,
        duration=info.get("duration"),
        audio_path=str(audio_path),
        video_path=str(video_path),
    )

    meta_file.write_text(
        json.dumps(asdict(assets), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return assets


ensure_directories()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python src/download.py "<youtube_url>"')
        sys.exit(1)

    result = download_youtube(sys.argv[1])
    print(json.dumps(asdict(result), indent=2, ensure_ascii=False))
