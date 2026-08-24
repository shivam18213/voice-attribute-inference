"""
Decodes arbitrary container/codec audio (wav, mp3, ogg/opus, m4a, amr,
g711, ...) into mono float32 PCM at a target sample rate, entirely
in-memory via OS pipes. No temp files are ever written, so raw caller
audio never touches disk -- see README: Privacy & Data Handling.
"""
from __future__ import annotations

import subprocess

import numpy as np


class AudioDecodeError(Exception):
    """Raised when ffmpeg cannot decode the supplied bytes."""


def decode_audio_bytes(data: bytes, target_sr: int = 16000, timeout_sec: int = 10) -> np.ndarray:
    """Decode `data` (bytes of any ffmpeg-supported container/codec) into a
    1-D float32 numpy array, mono, resampled to `target_sr`.
    """
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-i", "pipe:0",
        "-f", "f32le",
        "-ac", "1",
        "-ar", str(target_sr),
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=data,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("Decoding timed out") from exc
    except FileNotFoundError as exc:
        raise AudioDecodeError("ffmpeg is not installed in this environment") from exc

    if proc.returncode != 0 or not proc.stdout:
        stderr = proc.stderr.decode("utf-8", errors="ignore").strip()
        raise AudioDecodeError(stderr[:300] or "unknown ffmpeg error")

    return np.frombuffer(proc.stdout, dtype=np.float32)
