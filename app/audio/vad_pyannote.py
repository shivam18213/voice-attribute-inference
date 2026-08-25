"""
Optional, higher-accuracy VAD backend using pyannote.audio's neural
segmentation model, preferred over webrtcvad's energy/GMM-based
detection specifically because it's more robust in the noisy conditions
this brief calls out (trucks, warehouses, road noise) -- that robustness
gap was the actual reason to add this, not just "use the fancier tool".

Only invoked on the subset of requests where the cheap webrtcvad-based
check is already ambiguous (see inference/pipeline.py) -- it's slower
and carries a real access cost (see below), so it isn't worth paying on
every request when the fast path already agrees the audio is clearly
good or clearly silent.

ACCESS NOTE: pyannote's segmentation/VAD models are gated on Hugging
Face -- unlike the primary model, this is not a frictionless public
download. Using it requires:
  1. Accepting user conditions at hf.co/pyannote/segmentation
  2. Generating a personal access token at hf.co/settings/tokens
  3. Setting VOICEATTR_HF_TOKEN (or HF_TOKEN) before startup
Without a token, this component is unavailable and the service falls
back to webrtcvad-only, exactly like a primary-model load failure.
"""
from __future__ import annotations

import numpy as np


class PyannoteVAD:
    def __init__(self, hf_token: str):
        from pyannote.audio import Pipeline

        # pyannote.audio renamed this kwarg from `use_auth_token` to
        # `token` between the 3.x and 4.x lines -- confirmed against a
        # clean install (4.0.7) while building this, which raised
        # TypeError on the older kwarg name. This library moves fast
        # enough that it's worth re-checking against whatever version
        # actually resolves at build time.
        self.pipeline = Pipeline.from_pretrained(
            "pyannote/voice-activity-detection", token=hf_token
        )

    def speech_ratio(self, audio: np.ndarray, sample_rate: int) -> float:
        import torch

        duration_sec = len(audio) / float(sample_rate)
        if duration_sec <= 0:
            return 0.0

        waveform = torch.from_numpy(audio).float().unsqueeze(0)
        output = self.pipeline({"waveform": waveform, "sample_rate": sample_rate})

        speech_sec = sum(seg.duration for seg in output.get_timeline().support())
        return float(np.clip(speech_sec / duration_sec, 0.0, 1.0))
