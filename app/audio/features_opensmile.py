"""
Optional richer acoustic features for the heuristic fallback model,
using openSMILE's eGeMAPS functional set (88 features: pitch, jitter,
shimmer, HNR, formants, spectral slope, loudness...) instead of the
single librosa pitch estimate. Still just feeds a threshold-based
gender heuristic (see inference/heuristic_model.py) -- eGeMAPS' F0
extraction is more robust to noise/voicing errors than a raw pyin call,
which is the actual reason to prefer it when it's available, not
because "more features" is inherently better for a rule-based model.

LICENSE NOTE: the openSMILE toolkit itself (not just this Python
wrapper) is free for research/educational use, but its license
prohibits commercial products without a separate commercial license
from audEERING. Same category of constraint as the primary model --
see README.
"""
from __future__ import annotations

import numpy as np


class OpenSmileFeatures:
    def __init__(self):
        import opensmile

        self.smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )

    def mean_pitch_hz(self, audio: np.ndarray, sample_rate: int) -> float:
        """Mean voiced F0 in Hz, converted from eGeMAPS' semitone-scale
        output (semitones relative to 27.5Hz) back to Hz so it's a
        drop-in replacement for the librosa-based estimate."""
        features = self.smile.process_signal(audio, sample_rate)
        col = "F0semitoneFrom27.5Hz_sma3nz_amean"
        if col not in features.columns:
            return float("nan")
        semitones = float(features[col].iloc[0])
        if np.isnan(semitones) or semitones == 0.0:
            return float("nan")
        return 27.5 * (2.0 ** (semitones / 12.0))
