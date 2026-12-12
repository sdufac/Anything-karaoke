from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from static_ffmpeg import run

try:
    from download import OUTPUT_DIR, WORKSPACE_DIR, _ensure_binaries, ensure_directories
except ImportError:
    from src.download import OUTPUT_DIR, WORKSPACE_DIR, _ensure_binaries, ensure_directories

PAREN_RE = re.compile(r"\([^)]*\)")


@dataclass
class RenderedVideo:
    video_id: str
    ass_path: str
    output_path: str
    filename: str


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned[:120] if cleaned else "karaoke_output"


def _format_ass_time(seconds: float) -> str:
    total_cs = max(0, round(seconds * 100))
    hours = total_cs // 360000
    rem = total_cs % 360000
    minutes = rem // 6000
    rem = rem % 6000
    secs = rem // 100
    cs = rem % 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("{", "\\{").replace("}", "\\}")


def _filter_line_words(line: dict) -> list[dict]:
    filtered: list[dict] = []
    for w in line.get("words", []):
        cleaned = PAREN_RE.sub("", str(w.get("word", ""))).strip()
        if cleaned and re.search(r"\w", cleaned):
            filtered.append({
                "word": cleaned,
                "start": float(w["start"]),
                "end": float(w["end"]),
            })
    return filtered


def _build_karaoke_line(words: list[dict], fallback_text: str, display_start: float, display_end: float) -> str:
    if not words:
        cleaned_fallback = PAREN_RE.sub("", fallback_text).strip()
        return _escape_ass_text(cleaned_fallback)

    sung_start = float(words[0]["start"])
    parts: list[str] = []
    lead_cs = max(0, round((sung_start - display_start) * 100))
    if lead_cs > 0:
        parts.append(f"{{\\k{lead_cs}}}")

    cursor = sung_start
    for idx, word_info in enumerate(words):
        w_start = min(display_end, float(word_info["start"]))
        w_end = min(display_end, float(word_info["end"]))
        w_text = _escape_ass_text(word_info["word"])
        if not w_text:
            continue

        gap_cs = max(0, round((w_start - cursor) * 100))
        if gap_cs > 0:
            parts.append(f"{{\\k{gap_cs}}}")

        dur_cs = max(3, round((w_end - w_start) * 100))
        suffix = " " if idx < len(words) - 1 else ""
        parts.append(f"{{\\kf{dur_cs}}}{w_text}{suffix}")
        cursor = max(cursor, w_end)

    return "".join(parts)


def _generate_ass_file(lines: list[dict], ass_path: Path) -> None:
    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1920",
        "PlayResY: 1080",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: Karaoke,Arial,68,&H0000D7FF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,80,80,75,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    prepared: list[tuple[dict, list[dict], float, float]] = []
    for line in lines:
        words = _filter_line_words(line)
        if words:
            l_start = words[0]["start"]
            l_end = words[-1]["end"]
        else:
            cleaned = PAREN_RE.sub("", line.get("text", "")).strip()
            if not cleaned:
                continue
            l_start = float(line["start"])
            l_end = float(line["end"])
        prepared.append((line, words, l_start, l_end))

    events: list[str] = []
    prev_end = 0.0

    for idx, (line, words, line_start, line_end) in enumerate(prepared):
        display_start = max(prev_end, line_start - 0.3)
        display_end = max(display_start + 0.25, line_end + 0.1)

        if idx + 1 < len(prepared):
            next_line_start = prepared[idx + 1][2]
            if next_line_start > display_start + 0.2:
                display_end = min(display_end, next_line_start)

        karaoke_text = _build_karaoke_line(words, line.get("text", ""), display_start, display_end)
        if not karaoke_text:
            continue

        start_str = _format_ass_time(display_start)
        end_str = _format_ass_time(display_end)
        events.append(f"Dialogue: 0,{start_str},{end_str},Karaoke,,0,0,0,,{karaoke_text}")
        prev_end = display_end

    ass_path.write_text("\n".join(header + events) + "\n", encoding="utf-8")


def render_karaoke(
    video_id: str,
    workspace: Path = WORKSPACE_DIR,
    output_dir: Path = OUTPUT_DIR,
    force: bool = False,
    keep_vocals: bool = True,
) -> RenderedVideo:
    ensure_directories()
    _ensure_binaries()
    ffmpeg_bin, _ = run.get_or_fetch_platform_executables_else_raise()

    track_dir = workspace / video_id
    meta_file = track_dir / "metadata.json"
    video_path = track_dir / "video.mp4"
    audio_path = track_dir / ("source.wav" if keep_vocals else "instrumental.wav")
    aligned_path = track_dir / "aligned.json"

    for required in (meta_file, video_path, audio_path, aligned_path):
        if not required.exists():
            raise FileNotFoundError(f"Missing input file: {required}")

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    artist = meta.get("artist", "").strip()
    title = meta.get("title", "").strip()
    base_name = f"{artist} - {title}" if artist and title else (title or video_id)
    filename = f"{_sanitize_filename(base_name)}.mp4"

    ass_path = track_dir / "karaoke.ass"
    output_path = output_dir / filename

    if output_path.exists() and ass_path.exists() and not force:
        print(f"Using cached video for {video_id}")
        return RenderedVideo(
            video_id=video_id,
            ass_path=str(ass_path),
            output_path=str(output_path),
            filename=filename,
        )

    print(f"Generating karaoke subtitles for {video_id}")
    aligned = json.loads(aligned_path.read_text(encoding="utf-8"))
    _generate_ass_file(aligned.get("lines", []), ass_path)

    print(f"Rendering final video for {video_id} (keep_vocals={keep_vocals})")
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-vf",
        "ass=karaoke.ass",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(output_path),
    ]

    proc = subprocess.run(cmd, cwd=str(track_dir), capture_output=True, text=True)
    if proc.returncode != 0 or not output_path.exists():
        err_lines = proc.stderr.splitlines()[-8:] if proc.stderr else ["unknown error"]
        raise RuntimeError("FFmpeg render failed:\n" + "\n".join(err_lines))

    print(f"Render complete: {output_path}")
    return RenderedVideo(
        video_id=video_id,
        ass_path=str(ass_path),
        output_path=str(output_path),
        filename=filename,
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/render.py <video_id> [--no-vocals]")
        sys.exit(1)

    keep_vocals = "--no-vocals" not in sys.argv[2:]
    rendered = render_karaoke(sys.argv[1], force=True, keep_vocals=keep_vocals)
    print(json.dumps(asdict(rendered), indent=2, ensure_ascii=False))
