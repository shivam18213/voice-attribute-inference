"""
Orchestrates: quality gate -> model selection -> confidence calibration.

Design choices that make this the "reliability" layer of the service:
  * insufficient-quality audio short-circuits before any model runs
    (cheap, and honest -- we return 'unknown' instead of guessing).
  * a primary-model exception automatically falls back to the heuristic
    model rather than propagating a 500 to the caller.
  * degraded-quality audio still gets a prediction, but confidence is
    discounted rather than silently reported at face value.
"""
from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from app.audio.quality import assess_quality
from app.config import settings


class InferencePipeline:
    def __init__(self, primary_model: Optional[Any] = None, fallback_model: Optional[Any] = None):
        self.primary_model = primary_model
        self.fallback_model = fallback_model

    def run(self, audio: np.ndarray, sample_rate: int):
        t0 = time.perf_counter()
        quality, qmetrics = assess_quality(audio, sample_rate, settings)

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
