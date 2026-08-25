"""
Orchestrates: quality gate -> [optional escalation for ambiguous audio]
-> model selection -> confidence calibration.

Tiered by design, not because every tool must be used, but because
chaining pyannote + SpeechBrain enhancement + Whisper on every request
would blow the 500ms budget for no benefit on already-good audio:

  Tier 1 (always, ~ms):        webrtcvad + SNR + clipping (quality.py)
  Tier 2 (only if Tier 1 says "degraded", i.e. genuinely ambiguous):
                                pyannote VAD re-check, then -- if still
                                ambiguous -- SpeechBrain denoising +
                                re-check, then -- if *still* ambiguous
                                -- Whisper-tiny as a final tie-breaker.
  Tier 3:                      run the primary/fallback attribute model
                                on whichever audio (original or
                                enhanced) ended up better.

Each Tier 2 component is independently optional (config-gated, and
best-effort even when enabled -- a load failure just skips that step).
"good" and "insufficient" from Tier 1 skip Tier 2 entirely: clearly
good audio doesn't need more convincing, and clearly silent audio isn't
worth spending a denoiser on.
"""
from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from app.audio.quality import assess_quality
from app.config import settings


class InferencePipeline:
    def __init__(
        self,
        primary_model: Optional[Any] = None,
        fallback_model: Optional[Any] = None,
        pyannote_vad: Optional[Any] = None,
        speech_enhancer: Optional[Any] = None,
        whisper_confirmer: Optional[Any] = None,
    ):
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.pyannote_vad = pyannote_vad
        self.speech_enhancer = speech_enhancer
        self.whisper_confirmer = whisper_confirmer

    def _escalate_ambiguous_audio(self, audio: np.ndarray, sample_rate: int, qmetrics: dict):
        """Tier 2: only reached when Tier 1 quality == 'degraded'. Tries
        progressively more expensive signals until confident, returning
        (possibly-enhanced audio, new quality label, escalation trail)."""
        trail = []

        if self.pyannote_vad is not None:
            try:
                ratio = self.pyannote_vad.speech_ratio(audio, sample_rate)
                trail.append(f"pyannote_speech_ratio={ratio:.2f}")
                if ratio >= 0.4:
                    return audio, "good", trail
                if ratio < 0.1:
                    return audio, "insufficient", trail
            except Exception as exc:  # noqa: BLE001
                trail.append(f"pyannote_failed:{exc}")

        enhanced_audio = audio
        if self.speech_enhancer is not None:
            try:
                enhanced_audio = self.speech_enhancer.enhance(audio, sample_rate)
                new_quality, new_metrics = assess_quality(enhanced_audio, sample_rate, settings)
                trail.append(f"enhanced_quality={new_quality}")
                if new_quality == "good":
                    return enhanced_audio, "good", trail
            except Exception as exc:  # noqa: BLE001
                trail.append(f"enhancement_failed:{exc}")
                enhanced_audio = audio

        if self.whisper_confirmer is not None:
            try:
                confidence = self.whisper_confirmer.speech_confidence(enhanced_audio, sample_rate)
                trail.append(f"whisper_speech_confidence={confidence:.2f}")
                if confidence < 0.3:
                    return enhanced_audio, "insufficient", trail
                if confidence >= 0.6:
                    return enhanced_audio, "degraded", trail  # confirmed real speech, still noisy
            except Exception as exc:  # noqa: BLE001
                trail.append(f"whisper_failed:{exc}")

        return enhanced_audio, "degraded", trail  # no escalation resolved it -> stay conservative

    def run(self, audio: np.ndarray, sample_rate: int):
        t0 = time.perf_counter()
        quality, qmetrics = assess_quality(audio, sample_rate, settings)
        escalation_trail: list[str] = []

        if quality == "degraded" and (
            self.pyannote_vad or self.speech_enhancer or self.whisper_confirmer
        ):
            audio, quality, escalation_trail = self._escalate_ambiguous_audio(audio, sample_rate, qmetrics)
            qmetrics["escalation"] = escalation_trail

        if quality == "insufficient":
            result = {
                "gender": "unknown", "gender_confidence": 0.0,
                "age_bracket": "unknown", "age_confidence": 0.0,
            }
            used_model = "none"
        else:
            model = self.primary_model or self.fallback_model
            if model is None:
                raise RuntimeError("No inference model available (primary and fallback both missing)")
            used_model = "primary" if model is self.primary_model else "fallback"
            try:
                result = model.predict(audio, sample_rate)
            except Exception:
                if model is self.primary_model and self.fallback_model is not None:
                    result = self.fallback_model.predict(audio, sample_rate)
                    used_model = "fallback_after_error"
                else:
                    raise

            if quality == "degraded":
                result = dict(result)
                result["gender_confidence"] = round(result["gender_confidence"] * 0.7, 2)
                result["age_confidence"] = round(result["age_confidence"] * 0.7, 2)

        model_ms = int((time.perf_counter() - t0) * 1000)
        return result, quality, model_ms, used_model, qmetrics
