"""Pre-recorded clips played when a provider fails and TTS cannot be used."""

import wave
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

from voicestax.utils.logger import logger

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"


def bundled_clip_path(language: str) -> Path:
    """Bundled 'voice unavailable' clip for a language, falling back to English."""
    path = ASSETS_DIR / f"tts_unavailable_{language}.wav"
    return path if path.is_file() else ASSETS_DIR / "tts_unavailable_en.wav"


@lru_cache(maxsize=8)
def load_pcm_clip(path: str, target_rate: int) -> Optional[bytes]:
    """Read a mono 16-bit WAV and return PCM16 bytes at target_rate.

    Returns None (and logs a warning) if the file is missing or unsupported,
    so the caller can fall back to the text-only error.
    """
    try:
        with wave.open(path, "rb") as w:
            channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
            frames = w.readframes(w.getnframes())
    except (OSError, wave.Error, EOFError) as exc:
        logger.warning("[FallbackAudio] Cannot read %s: %s", path, exc)
        return None

    if channels != 1 or width != 2:
        logger.warning("[FallbackAudio] %s must be mono 16-bit (got %d ch, %d-bit)",
                       path, channels, width * 8)
        return None

    samples = np.frombuffer(frames, dtype="<i2")
    if rate != target_rate and samples.size:
        # Linear interpolation is enough for a short notification clip.
        n_out = int(round(samples.size * target_rate / rate))
        x_out = np.linspace(0, samples.size - 1, n_out)
        samples = np.interp(x_out, np.arange(samples.size), samples).round().astype("<i2")
    return samples.tobytes()
