from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass

try:
    from align import align_lyrics
    from download import download_youtube, ensure_directories
    from lyrics import fetch_lyrics
    from render import render_karaoke
    from separate import separate_audio
except ImportError:
    from src.align import align_lyrics
    from src.download import download_youtube, ensure_directories
    from src.lyrics import fetch_lyrics
    from src.render import render_karaoke
    from src.separate import separate_audio


@dataclass
class PipelineResult:
    video_id: str
    title: str
    artist: str
    language: str
    source_type: str
    lines_count: int
    output_path: str
    filename: str


def _notify(callback: Callable[[str], None] | None, message: str) -> None:
    print(message)
    if callback is not None:
        callback(message)


def _invoke(func: Callable, *args, force: bool = False, **kwargs):
    if "force" in inspect.signature(func).parameters:
        kwargs["force"] = force
    return func(*args, **kwargs)


def run_pipeline(
    url: str,
    force: bool = False,
    keep_vocals: bool = False,
    on_progress: Callable[[str], None] | None = None,
) -> PipelineResult:
    ensure_directories()

    _notify(on_progress, "Step 1/5: Downloading video and audio...")
    assets = _invoke(download_youtube, url, force=force)

    _notify(on_progress, f"Step 2/5: Separating vocals for {assets.video_id}...")
    _invoke(separate_audio, assets.video_id, force=force)

    _notify(on_progress, f"Step 3/5: Fetching lyrics for {assets.video_id}...")
    _invoke(fetch_lyrics, assets.video_id, force=force)

    _notify(on_progress, f"Step 4/5: Aligning lyrics with AI for {assets.video_id}...")
    aligned = _invoke(align_lyrics, assets.video_id, force=force)

    _notify(on_progress, f"Step 5/5: Rendering karaoke video for {assets.video_id}...")
    rendered = _invoke(render_karaoke, assets.video_id, force=force, keep_vocals=keep_vocals)

    print(f"Pipeline complete: {rendered.output_path}")
    return PipelineResult(
        video_id=assets.video_id,
        title=assets.title,
        artist=assets.artist,
        language=aligned.language,
        source_type=aligned.source_type,
        lines_count=len(aligned.lines),
        output_path=rendered.output_path,
        filename=rendered.filename,
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/pipeline.py <youtube_url> [--keep-vocals] [--force]")
        sys.exit(1)

    flags = set(sys.argv[2:])
    res = run_pipeline(
        sys.argv[1],
        force="--force" in flags,
        keep_vocals="--keep-vocals" in flags,
    )
    print(json.dumps(asdict(res), indent=2, ensure_ascii=False))
