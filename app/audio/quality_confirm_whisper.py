"""
Optional secondary confirmation signal for genuinely borderline quality
calls, using whisper-tiny's no-speech probability.

DELIBERATELY NOT used as the primary VAD: Whisper is trained for
transcription, and even getting no_speech_prob requires at least a
partial decode pass, not just an encoder pass -- real compute for a
signal webrtcvad/pyannote already give more cheaply. Its actual edge is
robustness: Whisper was trained on ~680k hours of diverse, noisy,
multilingual audio, so it can be a useful tie-breaker specifically when
the cheaper VADs disagree or land in the ambiguous middle -- confirming
"is this really speech under all this noise" rather than deciding
speech/non-speech on every call. Bounded to whisper-tiny and a short
clip to keep that tie-breaking cost small relative to skipping it
entirely.
"""
from __future__ import annotations

import numpy as np

MAX_CONFIRM_SECONDS = 5.0


class WhisperSpeechConfirmer:
    def __init__(self, model_size: str = "tiny"):
        import whisper

        self.model = whisper.load_model(model_size)

    def speech_confidence(self, audio: np.ndarray, sample_rate: int) -> float:
        """Returns an approximate P(speech), 1 - no_speech_prob, averaged
        over segments. Whisper expects 16kHz float32 mono, which is this
        service's internal sample rate throughout."""
        assert sample_rate == 16000, "WhisperSpeechConfirmer expects 16kHz audio"

        clip = audio[: int(MAX_CONFIRM_SECONDS * sample_rate)]
        result = self.model.transcribe(clip, fp16=False, condition_on_previous_text=False)
        segments = result.get("segments", [])
        if not segments:
            return 0.0
        no_speech_probs = [seg.get("no_speech_prob", 1.0) for seg in segments]
        return float(np.clip(1.0 - float(np.mean(no_speech_probs)), 0.0, 1.0))
