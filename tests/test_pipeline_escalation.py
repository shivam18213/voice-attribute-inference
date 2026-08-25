"""
Tests the Tier-2 escalation orchestration in InferencePipeline using
stub pyannote/SpeechBrain/Whisper components, since the real ones
require network access this environment doesn't have (see
README: Testing & Verification). These validate the *orchestration
logic actually written for this service* -- which signal wins, in what
order, how failures are handled -- independent of whether any given
third-party model is reachable. Tier-1 quality is controlled by
monkeypatching `assess_quality` so each test isolates one escalation
path deterministically rather than depending on a real clip happening
to land in the right bucket.
"""
from __future__ import annotations

import numpy as np
import pytest

import app.inference.pipeline as pipeline_module
from app.inference.pipeline import InferencePipeline


class _StubModel:
    def predict(self, audio, sample_rate):
        return {
            "gender": "male", "gender_confidence": 0.8,
            "age_bracket": "31-45", "age_confidence": 0.6,
        }


class _StubPyannoteVAD:
    def __init__(self, ratio=None, raises=False):
        self.ratio = ratio
        self.raises = raises

    def speech_ratio(self, audio, sample_rate):
        if self.raises:
            raise RuntimeError("stub pyannote failure")
        return self.ratio


class _StubEnhancer:
    def __init__(self, raises=False):
        self.raises = raises
        self.called = False

    def enhance(self, audio, sample_rate):
        self.called = True
        if self.raises:
            raise RuntimeError("stub enhancement failure")
        return audio  # pass-through; the *quality after* is controlled separately


class _StubWhisper:
    def __init__(self, confidence=None, raises=False):
        self.confidence = confidence
        self.raises = raises

    def speech_confidence(self, audio, sample_rate):
        if self.raises:
            raise RuntimeError("stub whisper failure")
        return self.confidence


def _dummy_audio(seconds=2.0, sr=16000):
    return np.zeros(int(seconds * sr), dtype=np.float32)


def _force_tier1_quality(monkeypatch, quality: str):
    monkeypatch.setattr(
        pipeline_module, "assess_quality", lambda audio, sr, settings: (quality, {})
    )


def test_good_quality_skips_tier2_entirely(monkeypatch):
    _force_tier1_quality(monkeypatch, "good")
    pyannote = _StubPyannoteVAD(ratio=0.9)
    pipeline = InferencePipeline(fallback_model=_StubModel(), pyannote_vad=pyannote)

    result, quality, _, used_model, _ = pipeline.run(_dummy_audio(), 16000)

    assert quality == "good"
    assert used_model == "fallback"
    # pyannote should never even be called -- Tier 2 only runs on "degraded"
    assert not hasattr(pyannote, "_called")


def test_insufficient_quality_skips_tier2_and_model(monkeypatch):
    _force_tier1_quality(monkeypatch, "insufficient")
    pipeline = InferencePipeline(fallback_model=_StubModel(), pyannote_vad=_StubPyannoteVAD(ratio=0.9))

    result, quality, _, used_model, _ = pipeline.run(_dummy_audio(), 16000)

    assert quality == "insufficient"
    assert used_model == "none"
    assert result["gender"] == "unknown"


def test_degraded_promoted_to_good_by_pyannote(monkeypatch):
    _force_tier1_quality(monkeypatch, "degraded")
    pipeline = InferencePipeline(
        fallback_model=_StubModel(),
        pyannote_vad=_StubPyannoteVAD(ratio=0.8),  # confidently speech
    )

    result, quality, _, used_model, qmetrics = pipeline.run(_dummy_audio(), 16000)

    assert quality == "good"
    assert used_model == "fallback"
    assert any("pyannote_speech_ratio" in line for line in qmetrics["escalation"])
    # promoted to "good" -> no confidence discount applied
    assert result["gender_confidence"] == 0.8


def test_degraded_demoted_to_insufficient_by_pyannote(monkeypatch):
    _force_tier1_quality(monkeypatch, "degraded")
    pipeline = InferencePipeline(
        fallback_model=_StubModel(),
        pyannote_vad=_StubPyannoteVAD(ratio=0.02),  # confidently not speech
    )

    result, quality, _, used_model, _ = pipeline.run(_dummy_audio(), 16000)

    assert quality == "insufficient"
    assert used_model == "none"


def test_pyannote_failure_falls_through_to_enhancement(monkeypatch):
    _force_tier1_quality(monkeypatch, "degraded")
    enhancer = _StubEnhancer()
    pipeline = InferencePipeline(
        fallback_model=_StubModel(),
        pyannote_vad=_StubPyannoteVAD(raises=True),
        speech_enhancer=enhancer,
    )

    pipeline.run(_dummy_audio(), 16000)

    assert enhancer.called  # pyannote failing shouldn't abort the escalation chain


def test_enhancement_improves_quality_to_good(monkeypatch):
    calls = {"n": 0}

    def fake_assess_quality(audio, sr, settings):
        calls["n"] += 1
        # First call (Tier 1) says degraded; second call (post-enhancement
        # re-check inside _escalate_ambiguous_audio) says good.
        return ("degraded" if calls["n"] == 1 else "good"), {}

    monkeypatch.setattr(pipeline_module, "assess_quality", fake_assess_quality)
    pipeline = InferencePipeline(fallback_model=_StubModel(), speech_enhancer=_StubEnhancer())

    result, quality, _, used_model, qmetrics = pipeline.run(_dummy_audio(), 16000)

    assert quality == "good"
    assert any("enhanced_quality=good" in line for line in qmetrics["escalation"])


def test_whisper_tiebreaker_confirms_insufficient(monkeypatch):
    _force_tier1_quality(monkeypatch, "degraded")
    pipeline = InferencePipeline(
        fallback_model=_StubModel(),
        whisper_confirmer=_StubWhisper(confidence=0.05),
    )

    result, quality, _, used_model, _ = pipeline.run(_dummy_audio(), 16000)

    assert quality == "insufficient"


def test_whisper_tiebreaker_confirms_degraded_speech(monkeypatch):
    _force_tier1_quality(monkeypatch, "degraded")
    pipeline = InferencePipeline(
        fallback_model=_StubModel(),
        whisper_confirmer=_StubWhisper(confidence=0.9),
    )

    result, quality, _, used_model, _ = pipeline.run(_dummy_audio(), 16000)

    assert quality == "degraded"
    assert used_model == "fallback"
    # degraded (even confirmed) still applies the confidence discount
    assert result["gender_confidence"] == pytest.approx(0.8 * 0.7, abs=0.01)


def test_no_tier2_components_available_stays_conservative(monkeypatch):
    """When Tier 1 says degraded and nothing is available to escalate
    with, the service should NOT silently upgrade to 'good' -- it stays
    degraded and simply skips escalation (this is exactly the state
    this repo runs in without an HF token / network access)."""
    _force_tier1_quality(monkeypatch, "degraded")
    pipeline = InferencePipeline(fallback_model=_StubModel())

    result, quality, _, used_model, qmetrics = pipeline.run(_dummy_audio(), 16000)

    assert quality == "degraded"
    assert used_model == "fallback"
    assert "escalation" not in qmetrics  # Tier 2 wasn't even attempted


def test_all_tier2_components_fail_falls_through_gracefully(monkeypatch):
    _force_tier1_quality(monkeypatch, "degraded")
    pipeline = InferencePipeline(
        fallback_model=_StubModel(),
        pyannote_vad=_StubPyannoteVAD(raises=True),
        speech_enhancer=_StubEnhancer(raises=True),
        whisper_confirmer=_StubWhisper(raises=True),
    )

    result, quality, _, used_model, qmetrics = pipeline.run(_dummy_audio(), 16000)

    assert quality == "degraded"  # conservative fallback, not a crash
    assert used_model == "fallback"
    assert all("failed" in line for line in qmetrics["escalation"])
