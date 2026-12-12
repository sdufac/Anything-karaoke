from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import stable_whisper
import torch
import whisper

try:
    from download import WORKSPACE_DIR, _ensure_binaries, ensure_directories
except ImportError:
    from src.download import WORKSPACE_DIR, _ensure_binaries, ensure_directories

WHISPER_MODEL_NAME = "large-v3-turbo"
PAREN_RE = re.compile(r"\([^)]*\)")


@dataclass
class AlignedLyrics:
    video_id: str
    language: str
    source_type: str
    lines: list[dict]


def _strip_adlibs(text: str) -> str:
    cleaned = PAREN_RE.sub("", text)
    cleaned = re.sub(r"\s+([,?!.;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not re.search(r"\w", cleaned):
        return ""
    return cleaned


def _detect_language(model: whisper.Whisper, audio: np.ndarray) -> str:
    trimmed = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(trimmed, n_mels=model.dims.n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    detected = max(probs, key=probs.get)
    return str(detected)


def _smooth_words(words: list[dict]) -> list[dict]:
    if not words:
        return []
    smoothed: list[dict] = []
    for idx, item in enumerate(words):
        s = max(0.0, float(item["start"]))
        e = max(s + 0.05, float(item["end"]))
        if idx > 0 and s < smoothed[-1]["end"]:
            s = smoothed[-1]["end"]
            e = max(s + 0.05, e)
        smoothed.append({
            "word": item["word"],
            "start": round(s, 3),
            "end": round(e, 3),
        })
    return smoothed


def _prevent_line_overlaps(lines: list[dict]) -> list[dict]:
    for idx in range(len(lines) - 1):
        next_start = lines[idx + 1]["start"]
        if lines[idx]["end"] > next_start:
            lines[idx]["end"] = next_start
            words = lines[idx].get("words", [])
            for w in words:
                if w["start"] >= next_start:
                    w["start"] = round(max(0.0, next_start - 0.05), 3)
                if w["end"] > next_start:
                    w["end"] = round(next_start, 3)
    return lines


def _map_aligned_result(result, clean_lines: list[str]) -> list[dict]:
    flat_words = [
        {
            "word": w.word.strip(),
            "start": round(float(w.start), 3),
            "end": round(float(w.end), 3),
        }
        for seg in result.segments
        for w in seg.words
        if w.word.strip()
    ]

    structured_lines: list[dict] = []
    word_idx = 0
    for clean_text in clean_lines:
        tokens = clean_text.split()
        if not tokens:
            continue

        mapped: list[dict] = []
        for token in tokens:
            if word_idx < len(flat_words):
                w = flat_words[word_idx]
                mapped.append({
                    "word": token,
                    "start": w["start"],
                    "end": w["end"],
                })
                word_idx += 1

        line_words = _smooth_words(mapped)
        if line_words:
            structured_lines.append({
                "start": line_words[0]["start"],
                "end": line_words[-1]["end"],
                "text": clean_text,
                "words": line_words,
            })

    return _prevent_line_overlaps(structured_lines)


def _transcribe_lines(model: whisper.Whisper, audio: np.ndarray, language: str) -> list[dict]:
    result = model.transcribe(audio, language=language, verbose=False)
    structured_lines: list[dict] = []

    for seg in result.segments:
        raw_words = [
            {
                "word": _strip_adlibs(w.word.strip()),
                "start": round(float(w.start), 3),
                "end": round(float(w.end), 3),
            }
            for w in seg.words
        ]
        filtered_words = [w for w in raw_words if w["word"]]
        line_words = _smooth_words(filtered_words)
        clean_text = _strip_adlibs(seg.text.strip())
        if line_words and clean_text:
            structured_lines.append({
                "start": line_words[0]["start"],
                "end": line_words[-1]["end"],
                "text": clean_text,
                "words": line_words,
            })

    return _prevent_line_overlaps(structured_lines)


def align_lyrics(video_id: str, workspace: Path = WORKSPACE_DIR, force: bool = False) -> AlignedLyrics:
    ensure_directories()
    _ensure_binaries()

    track_dir = workspace / video_id
    vocals_path = track_dir / "vocals.wav"
    lyrics_file = track_dir / "lyrics.json"
    aligned_file = track_dir / "aligned.json"

    if not vocals_path.exists():
        raise FileNotFoundError(f"Vocals file not found: {vocals_path}")
    if not lyrics_file.exists():
        raise FileNotFoundError(f"Lyrics file not found: {lyrics_file}")

    if aligned_file.exists() and not force:
        print(f"Using cached alignment for {video_id}")
        return AlignedLyrics(**json.loads(aligned_file.read_text(encoding="utf-8")))

    lyrics_data = json.loads(lyrics_file.read_text(encoding="utf-8"))
    source_type = lyrics_data["source_type"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading Whisper model ({WHISPER_MODEL_NAME}) on {device}")
    model = stable_whisper.load_model(WHISPER_MODEL_NAME, device=device)
    audio = whisper.load_audio(str(vocals_path))
    language = _detect_language(model, audio)
    print(f"Detected language: {language}")

    clean_lines = [
        cleaned
        for line in lyrics_data.get("lines", [])
        if (cleaned := _strip_adlibs(line.get("text", "")))
    ]

    if source_type in {"synced", "plain"} and clean_lines:
        print(f"Aligning {source_type} lyrics with AI")
        clean_plain_text = "\n".join(clean_lines)
        max_step = max(100, getattr(model.dims, "n_text_ctx", 448) - 6)
        result = model.align(
            audio,
            clean_plain_text,
            language=language,
            original_split=True,
            token_step=max_step,
            verbose=False,
        )
        final_lines = _map_aligned_result(result, clean_lines)
    else:
        print("Transcribing vocals with AI")
        final_lines = _transcribe_lines(model, audio, language)

    aligned = AlignedLyrics(
        video_id=video_id,
        language=language,
        source_type=source_type,
        lines=final_lines,
    )
    aligned_file.write_text(json.dumps(asdict(aligned), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Alignment complete ({len(final_lines)} lines)")
    return aligned


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/align.py <video_id>")
        sys.exit(1)

    res = align_lyrics(sys.argv[1], force=True)
    print(json.dumps(asdict(res), indent=2, ensure_ascii=False))
