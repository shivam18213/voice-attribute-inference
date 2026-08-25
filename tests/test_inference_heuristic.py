from __future__ import annotations

import numpy as np
import pytest

from app.audio.codecs import decode_stream_chunk, mulaw_to_pcm_float32, pcm16_to_float32
from app.audio.ingestion import decode_audio_bytes
from app.inference.heuristic_model import HeuristicAttributeModel


def test_heuristic_model_leans_male_on_low_pitch(low_pitch_wav_bytes):
    audio = decode_audio_bytes(low_pitch_wav_bytes, target_sr=16000)
    result = HeuristicAttributeModel().predict(audio, 16000)
    assert result["gender"] == "male"
    assert result["gender_confidence"] > 0
    assert result["age_bracket"] == "unknown"  # fallback never guesses age


def test_heuristic_model_leans_female_on_high_pitch(high_pitch_wav_bytes):
    audio = decode_audio_bytes(high_pitch_wav_bytes, target_sr=16000)
    result = HeuristicAttributeModel().predict(audio, 16000)
    assert result["gender"] == "female"
    assert result["gender_confidence"] > 0


def test_heuristic_model_returns_unknown_on_silence(silent_wav_bytes):
    audio = decode_audio_bytes(silent_wav_bytes, target_sr=16000)
    result = HeuristicAttributeModel().predict(audio, 16000)
    assert result["gender"] == "unknown"
    assert result["gender_confidence"] == 0.0


def test_pcm16_roundtrip():
    original = np.array([0.5, -0.5, 0.25, -0.25], dtype=np.float32)
    pcm_bytes = (original * 32767).astype("<i2").tobytes()
    decoded = pcm16_to_float32(pcm_bytes)
    assert np.allclose(decoded, original, atol=1e-3)


def test_mulaw_decode_is_finite_and_bounded():
    # Full byte range 0-255 covers every mu-law codeword.
    mulaw_bytes = bytes(range(256))
    decoded = mulaw_to_pcm_float32(mulaw_bytes)
    assert len(decoded) == 256
    assert np.all(np.isfinite(decoded))
    assert np.all(np.abs(decoded) <= 1.0)


def test_mulaw_silence_byte_decodes_near_zero():
    # 0xFF is the mu-law codeword for (positive) zero.
    decoded = mulaw_to_pcm_float32(bytes([0xFF]))
    assert abs(decoded[0]) < 0.01


def test_decode_stream_chunk_resamples():
    pcm_bytes = (np.zeros(1600, dtype=np.float32) * 32767).astype("<i2").tobytes()
    audio = decode_stream_chunk(pcm_bytes, "pcm_s16le", source_sr=8000, target_sr=16000)
    assert len(audio) == 3200  # 0.2s @ 8kHz upsampled to 0.2s @ 16kHz


def test_opensmile_pitch_matches_known_tone(low_pitch_wav_bytes):
    """low_pitch_wav_bytes is synthesized at f0=120Hz (see conftest.py) --
    openSMILE's eGeMAPS extraction should recover something close to
    that, and the heuristic model should still classify it correctly
    when using openSMILE as its pitch source instead of librosa."""
    opensmile = pytest.importorskip("opensmile")
    from app.audio.features_opensmile import OpenSmileFeatures
    from app.inference.heuristic_model import HeuristicAttributeModel

    audio = decode_audio_bytes(low_pitch_wav_bytes, target_sr=16000)
    feats = OpenSmileFeatures()
    pitch_hz = feats.mean_pitch_hz(audio, 16000)

    assert 90 < pitch_hz < 150  # within a reasonable band of the true 120Hz

    model = HeuristicAttributeModel(opensmile_features=feats)
    result = model.predict(audio, 16000)
    assert result["gender"] == "male"
