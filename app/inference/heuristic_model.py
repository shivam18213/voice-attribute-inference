"""
Lightweight, model-free fallback used when the primary transformer model
can't load (no network access to fetch weights, GPU unavailable and CPU
would blow the latency budget, etc.) or as a fast sanity path. Exposes
the same `.predict(audio, sample_rate) -> dict` interface as the primary
model so the pipeline can swap between them transparently.

Gender is estimated from median/mean pitch (F0) -- a well-established,
if approximate, acoustic correlate. Preferentially uses openSMILE's
eGeMAPS pitch extraction when available (more robust voicing detection
in noise); falls back to librosa's pYIN otherwise -- same best-effort
resilience pattern as the rest of this service. Age from acoustics
alone is not reliable enough to report responsibly, so this fallback
always returns 'unknown' for age rather than fabricate a bracket.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import librosa


def _median_voiced_f0_librosa(audio: np.ndarray, sample_rate: int) -> float:
    if len(audio) < sample_rate * 0.2:  # pyin needs a minimum window
        return float("nan")
    f0, voiced_flag, _ = librosa.pyin(
        audio,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=sample_rate,
    )
    if f0 is None:
        return float("nan")
    voiced = f0[voiced_flag] if voiced_flag is not None else f0
    voiced = voiced[~np.isnan(voiced)]
    if len(voiced) == 0:
        return float("nan")
    return float(np.median(voiced))


class HeuristicAttributeModel:
    def __init__(self, opensmile_features: Optional["OpenSmileFeatures"] = None):  # noqa: F821
        self._opensmile = opensmile_features

    def _estimate_pitch_hz(self, audio: np.ndarray, sample_rate: int) -> float:
        if self._opensmile is not None:
            try:
                pitch = self._opensmile.mean_pitch_hz(audio, sample_rate)
                if not np.isnan(pitch):
                    return pitch
            except Exception:  # noqa: BLE001 - fall through to librosa
                pass
        return _median_voiced_f0_librosa(audio, sample_rate)

    def predict(self, audio: np.ndarray, sample_rate: int) -> dict:
        f0 = self._estimate_pitch_hz(audio, sample_rate)
        if np.isnan(f0):
            return {
                "gender": "unknown", "gender_confidence": 0.0,
                "age_bracket": "unknown", "age_confidence": 0.0,
                "raw_age_years": None,
            }

        # Classic F0 thresholds (~165-180Hz is the typical ambiguous band
        # between adult male and female speakers); anything in-between is
        # reported as unknown rather than a low-confidence coin flip.
        if f0 < 160:
            gender, conf = "male", 0.5 + min(0.4, (165 - f0) / 80)
        elif f0 > 185:
            gender, conf = "female", 0.5 + min(0.4, (f0 - 180) / 80)
        else:
            gender, conf = "unknown", 0.3

        return {
            "gender": gender,
            "gender_confidence": round(float(np.clip(conf, 0.0, 0.9)), 2),
            "age_bracket": "unknown",
            "age_confidence": 0.0,
            "raw_age_years": None,
        }
