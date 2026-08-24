from __future__ import annotations

import numpy as np
import pytest

from app.audio.ingestion import decode_audio_bytes
from app.audio.quality import assess_quality, detect_clipping_ratio, estimate_snr_db
from app.config import settings


def _tone_with_gaps(sr: int, duration: float) -> np.ndarray:
    """Alternating tone/silence, like speech with pauses between words --
    real recordings have this loud/quiet contrast; a flat continuous tone
    (no gaps) doesn't, so it isn't a meaningful SNR-proxy test signal."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    tone = 0.4 * np.sin(2 * np.pi * 150 * t)
    envelope = (np.sin(2 * np.pi * 1.0 * t) > 0).astype(np.float32)  # on/off @ 1Hz
    return (tone * envelope).astype(np.float32)


def test_snr_estimate_ranks_clean_above_noisy():
    sr = 16000
    clean = _tone_with_gaps(sr, 2.0)
    # Background noise fills in what would otherwise be silence, shrinking
    # the loud/quiet contrast the estimator relies on -- lower "SNR".
    noisy = clean + (0.25 * np.random.RandomState(0).randn(len(clean))).astype(np.float32)

    assert estimate_snr_db(clean) > estimate_snr_db(noisy)


def test_clipping_detection():
    audio = np.array([0.1, 0.99, 1.0, -1.0, 0.05, 0.02] * 100, dtype=np.float32)
    ratio = detect_clipping_ratio(audio)
    assert ratio == pytest.approx(0.5)  # 3 of every 6 samples (0.99, 1.0, -1.0) are at/over threshold


def test_assess_quality_flags_silence_as_insufficient(silent_wav_bytes):
    audio = decode_audio_bytes(silent_wav_bytes, target_sr=settings.sample_rate)
    quality, metrics = assess_quality(audio, settings.sample_rate, settings)
    assert quality == "insufficient"


def test_assess_quality_flags_short_clip_as_insufficient(too_short_wav_bytes):
    audio = decode_audio_bytes(too_short_wav_bytes, target_sr=settings.sample_rate)
    quality, metrics = assess_quality(audio, settings.sample_rate, settings)
    assert quality == "insufficient"
    assert metrics["reason"] == "duration_too_short"
