"""
Codec helpers for the WebSocket streaming path, where clients send raw
(headerless) audio frames rather than a container ffmpeg can sniff.
Supports the two encodings most real-time telephony stacks use: 16-bit
linear PCM, and G.711 mu-law (the default for many carrier/PBX feeds).

mu-law is decoded directly with numpy rather than the stdlib `audioop`
module, which is deprecated as of Python 3.11 and removed in 3.13.
"""
from __future__ import annotations

import numpy as np
import librosa

SUPPORTED_STREAM_ENCODINGS = {"pcm_s16le", "mulaw"}


def pcm16_to_float32(data: bytes) -> np.ndarray:
    if len(data) % 2:
        data = data[:-1]  # drop a trailing odd byte from a mid-frame cut
    if not data:
        return np.zeros(0, dtype=np.float32)
    pcm16 = np.frombuffer(data, dtype="<i2")
    return pcm16.astype(np.float32) / 32768.0


def mulaw_to_pcm_float32(data: bytes) -> np.ndarray:
    """Vectorized G.711 mu-law decode (ITU-T G.711)."""
    if not data:
        return np.zeros(0, dtype=np.float32)
    mu = np.frombuffer(data, dtype=np.uint8).astype(np.int32)
    mu = (~mu) & 0xFF
    sign = mu & 0x80
    exponent = (mu >> 4) & 0x07
    mantissa = mu & 0x0F
    magnitude = ((mantissa << 3) + 0x84) << exponent
    magnitude -= 0x84
    pcm16 = np.where(sign != 0, -magnitude, magnitude).astype(np.int16)
    return pcm16.astype(np.float32) / 32768.0


def decode_stream_chunk(data: bytes, encoding: str, source_sr: int, target_sr: int) -> np.ndarray:
    if encoding == "mulaw":
        audio = mulaw_to_pcm_float32(data)
    elif encoding == "pcm_s16le":
        audio = pcm16_to_float32(data)
    else:
        raise ValueError(f"Unsupported stream encoding: {encoding}")

    if source_sr != target_sr and len(audio) > 0:
        audio = librosa.resample(audio, orig_sr=source_sr, target_sr=target_sr)
    return audio
