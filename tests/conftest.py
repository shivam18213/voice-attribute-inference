from __future__ import annotations

import io

import numpy as np
import pytest
import soundfile as sf


def _synth_tone_wav(f0: float, duration: float = 3.0, sr: int = 16000, noise: float = 0.02) -> bytes:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = (
        0.3 * np.sin(2 * np.pi * f0 * t)
        + 0.1 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.03 * np.sin(2 * np.pi * 3 * f0 * t)
        + noise * np.random.RandomState(0).randn(len(t))
    ).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV")
    return buf.getvalue()


@pytest.fixture
def low_pitch_wav_bytes() -> bytes:
    """~120Hz fundamental -- heuristic model should lean 'male'."""
    return _synth_tone_wav(f0=120.0)


@pytest.fixture
def high_pitch_wav_bytes() -> bytes:
    """~220Hz fundamental -- heuristic model should lean 'female'."""
    return _synth_tone_wav(f0=220.0)


@pytest.fixture
def silent_wav_bytes() -> bytes:
    sr = 16000
    signal = np.zeros(int(sr * 2.0), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV")
    return buf.getvalue()


@pytest.fixture
def too_short_wav_bytes() -> bytes:
    sr = 16000
    signal = 0.2 * np.random.RandomState(1).randn(int(sr * 0.3)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV")
    return buf.getvalue()
