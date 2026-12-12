from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from audio_separator.separator import Separator

try:
    from download import ROOT_DIR, WORKSPACE_DIR, _ensure_binaries, ensure_directories
except ImportError:
    from src.download import ROOT_DIR, WORKSPACE_DIR, _ensure_binaries, ensure_directories

MODELS_DIR = ROOT_DIR / "models"
SEPARATOR_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


@dataclass
class SeparatedStems:
    video_id: str
    vocals_path: str
    instrumental_path: str


def separate_audio(video_id: str, workspace: Path = WORKSPACE_DIR) -> SeparatedStems:
    ensure_directories()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_binaries()

    track_dir = workspace / video_id
    source_wav = track_dir / "source.wav"
    if not source_wav.exists():
        raise FileNotFoundError(f"Source audio not found: {source_wav}")

    vocals_path = track_dir / "vocals.wav"
    instrumental_path = track_dir / "instrumental.wav"

    if vocals_path.exists() and instrumental_path.exists():
        print(f"Using cached stems for {video_id}")
        return SeparatedStems(
            video_id=video_id,
            vocals_path=str(vocals_path),
            instrumental_path=str(instrumental_path),
        )

    print(f"Separating vocals for {video_id}")
    separator = Separator(
        log_level=logging.WARNING,
        model_file_dir=str(MODELS_DIR),
        output_dir=str(track_dir),
        output_format="WAV",
    )
    separator.load_model(model_filename=SEPARATOR_MODEL)
    output_files = separator.separate(
        str(source_wav),
        {"Vocals": "vocals", "Instrumental": "instrumental"},
    )

    for file_str in output_files:
        generated = Path(file_str)
        if not generated.is_absolute():
            generated = track_dir / generated
        if not generated.exists():
            continue
        lower_name = generated.name.lower()
        if "vocals" in lower_name and generated != vocals_path:
            generated.replace(vocals_path)
        elif "instrumental" in lower_name and generated != instrumental_path:
            generated.replace(instrumental_path)

    if not vocals_path.exists() or not instrumental_path.exists():
        raise RuntimeError("Audio separation failed")

    print(f"Separation complete for {video_id}")
    return SeparatedStems(
        video_id=video_id,
        vocals_path=str(vocals_path),
        instrumental_path=str(instrumental_path),
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/separate.py <video_id>")
        sys.exit(1)

    stems = separate_audio(sys.argv[1])
    print(json.dumps(asdict(stems), indent=2))
