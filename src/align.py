from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import stable_whisper
import torch
import whisper

try:
    from download import WORKSPACE_DIR, _ensure_binaries, ensure_directories
except ImportError:
    from src.download import WORKSPACE_DIR, _ensure_binaries, ensure_directories

WHISPER_MODEL_NAME = "large-v3-turbo"


@dataclass
class AlignedLyrics:
    video_id: str
    language: str
    source_type: str
    lines: list[dict]


def _detect_language(model: whisper.Whisper, vocals_path: Path) -> str:
    audio = whisper.load_audio(str(vocals_path))
    trimmed = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(trimmed, n_mels=model.dims.n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    detected = max(probs, key=probs.get)
    return str(detected)


def _distribute_words_evenly(text: str, start: float, end: float) -> list[dict]:
    tokens = text.split()
    if not tokens:
        return []
    total_chars = sum(len(t) for t in tokens) or 1
    duration = max(0.2, end - start)
    cursor = start
    words: list[dict] = []
    for token in tokens:
        word_dur = duration * (len(token) / total_chars)
        w_start = round(cursor, 3)
        w_end = round(min(end, cursor + word_dur), 3)
        words.append({"word": token, "start": w_start, "end": max(w_start + 0.05, w_end)})
        cursor += word_dur
    return words


def _regroup_words_into_lines(aligned_words: list[dict], target_lines: list[dict], synced: bool) -> list[dict]:
    structured_lines: list[dict] = []
    word_idx = 0
    total_words = len(aligned_words)

    for line_info in target_lines:
        raw_text = line_info["text"]
        tokens = raw_text.split()
        if not tokens:
            continue

        line_words: list[dict] = []
        for token in tokens:
            if word_idx < total_words:
                w = aligned_words[word_idx]
                line_words.append({
                    "word": token,
                    "start": round(float(w["start"]), 3),
                    "end": round(float(w["end"]), 3),
                })
                word_idx += 1

        if synced:
            l_start = float(line_info["start"])
            l_end = float(line_info["end"])
            valid_in_window = [
                w for w in line_words
                if w["start"] >= l_start - 1.5 and w["end"] <= l_end + 1.5
            ]
            if len(valid_in_window) < len(tokens):
                line_words = _distribute_words_evenly(raw_text, l_start, l_end)
            structured_lines.append({
                "start": round(l_start, 3),
                "end": round(l_end, 3),
                "text": raw_text,
                "words": line_words,
            })
        elif line_words:
            structured_lines.append({
                "start": line_words[0]["start"],
                "end": line_words[-1]["end"],
                "text": raw_text,
                "words": line_words,
            })

    return structured_lines


def align_lyrics(video_id: str, workspace: Path = WORKSPACE_DIR) -> AlignedLyrics:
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

    if aligned_file.exists():
        print(f"Using cached alignment for {video_id}")
        return AlignedLyrics(**json.loads(aligned_file.read_text(encoding="utf-8")))

    lyrics_data = json.loads(lyrics_file.read_text(encoding="utf-8"))
    source_type = lyrics_data["source_type"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading Whisper model ({WHISPER_MODEL_NAME}) on {device}")
    model = stable_whisper.load_model(WHISPER_MODEL_NAME, device=device)
    language = _detect_language(model, vocals_path)
    print(f"Detected language: {language}")

    final_lines: list[dict] = []

    if source_type in {"synced", "plain"} and lyrics_data["plain_text"]:
        print(f"Aligning {source_type} lyrics with audio")
        result = model.align(str(vocals_path), lyrics_data["plain_text"], language=language)
        flat_words = [
            {"word": w.word.strip(), "start": w.start, "end": w.end}
            for seg in result.segments
            for w in seg.words
            if w.word.strip()
        ]
        final_lines = _regroup_words_into_lines(
            flat_words,
            lyrics_data["lines"],
            synced=(source_type == "synced"),
        )
    else:
        print("Transcribing vocals with AI")
        result = model.transcribe(str(vocals_path), language=language)
        for seg in result.segments:
            words = [
                {
                    "word": w.word.strip(),
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                }
                for w in seg.words
                if w.word.strip()
            ]
            if words:
                final_lines.append({
                    "start": words[0]["start"],
                    "end": words[-1]["end"],
                    "text": seg.text.strip(),
                    "words": words,
                })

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

    res = align_lyrics(sys.argv[1])
    print(json.dumps(asdict(res), indent=2, ensure_ascii=False))
