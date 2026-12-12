from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import syncedlyrics
from dotenv import load_dotenv

try:
    from download import WORKSPACE_DIR, ensure_directories
except ImportError:
    from src.download import WORKSPACE_DIR, ensure_directories

load_dotenv()

LRC_LINE_RE = re.compile(r"^\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\](.*)$")
TAG_RE = re.compile(r"\[.*?\]")


@dataclass
class LyricsData:
    video_id: str
    source_type: str
    lines: list[dict]
    plain_text: str


def _clean_text_line(text: str) -> str:
    cleaned = TAG_RE.sub("", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def _parse_lrc(lrc_content: str, max_duration: float | None = None) -> list[dict]:
    raw_entries: list[tuple[float, str]] = []
    for raw_line in lrc_content.splitlines():
        match = LRC_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        minutes = int(match.group(1))
        seconds = int(match.group(2))
        frac_str = match.group(3) or "0"
        millis = int(frac_str.ljust(3, "0")[:3])
        timestamp = minutes * 60.0 + seconds + millis / 1000.0
        text = _clean_text_line(match.group(4))
        if text and text not in {"♪", "Instrumental"}:
            raw_entries.append((timestamp, text))

    parsed_lines: list[dict] = []
    for idx, (start, text) in enumerate(raw_entries):
        if idx + 1 < len(raw_entries):
            next_start = raw_entries[idx + 1][0]
            end = max(start + 0.4, min(next_start, start + 10.0))
        elif max_duration and max_duration > start:
            end = min(max_duration, start + 6.0)
        else:
            end = start + 4.0

        parsed_lines.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "text": text,
        })

    return parsed_lines


def _clean_plain_lyrics(raw_text: str) -> list[str]:
    clean_lines: list[str] = []
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or (stripped.startswith("[") and stripped.endswith("]")):
            continue
        cleaned = _clean_text_line(stripped)
        if cleaned:
            clean_lines.append(cleaned)
    return clean_lines


def fetch_lyrics(video_id: str, workspace: Path = WORKSPACE_DIR) -> LyricsData:
    ensure_directories()
    track_dir = workspace / video_id
    meta_file = track_dir / "metadata.json"
    lyrics_file = track_dir / "lyrics.json"

    if not meta_file.exists():
        raise FileNotFoundError(f"Metadata not found: {meta_file}")

    if lyrics_file.exists():
        print(f"Using cached lyrics for {video_id}")
        return LyricsData(**json.loads(lyrics_file.read_text(encoding="utf-8")))

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    artist = meta.get("artist", "").strip()
    title = meta.get("title", "").strip()
    duration = meta.get("duration")
    query = f"{title} {artist}".strip()

    print(f"Searching synced lyrics for: {query}")
    synced_lrc = syncedlyrics.search(query, synced_only=True)
    if synced_lrc:
        lines = _parse_lrc(synced_lrc, float(duration) if duration else None)
        if lines:
            plain_text = "\n".join(item["text"] for item in lines)
            data = LyricsData(
                video_id=video_id,
                source_type="synced",
                lines=lines,
                plain_text=plain_text,
            )
            lyrics_file.write_text(json.dumps(asdict(data), indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Synced lyrics found ({len(lines)} lines)")
            return data

    print(f"Searching plain lyrics for: {query}")
    plain_raw = syncedlyrics.search(query, plain_only=True)
    if plain_raw:
        clean_lines = _clean_plain_lyrics(plain_raw)
        if clean_lines:
            lines = [{"text": line} for line in clean_lines]
            plain_text = "\n".join(clean_lines)
            data = LyricsData(
                video_id=video_id,
                source_type="plain",
                lines=lines,
                plain_text=plain_text,
            )
            lyrics_file.write_text(json.dumps(asdict(data), indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Plain lyrics found ({len(clean_lines)} lines)")
            return data

    print("No lyrics found in databases, falling back to AI transcription")
    data = LyricsData(
        video_id=video_id,
        source_type="none",
        lines=[],
        plain_text="",
    )
    lyrics_file.write_text(json.dumps(asdict(data), indent=2, ensure_ascii=False), encoding="utf-8")
    return data


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/lyrics.py <video_id>")
        sys.exit(1)

    res = fetch_lyrics(sys.argv[1])
    print(json.dumps(asdict(res), indent=2, ensure_ascii=False))
