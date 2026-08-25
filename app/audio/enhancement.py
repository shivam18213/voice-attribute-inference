"""
Optional speech enhancement (denoising) using SpeechBrain's MetricGAN+,
pretrained on Voicebank-DEMAND (16kHz, Apache-2.0 -- no licensing
caveat, unlike the primary model or openSMILE). This is the concrete
implementation of the "add lightweight speech enhancement ahead of the
quality gate" improvement from the design write-up.

Only applied to audio the cheap first-pass gate already flagged as
noisy (see inference/pipeline.py): running a denoising network on every
clean call would spend real CPU time for no benefit. Best-effort: if
the model can't load, enhancement is skipped and the pipeline proceeds
on the original audio, same resilience pattern as everything else here.
"""
from __future__ import annotations

import numpy as np

NATIVE_SAMPLE_RATE = 16000  # what metricgan-plus-voicebank was trained on


class SpeechEnhancer:
    def __init__(self):
        from speechbrain.inference.enhancement import SpectralMaskEnhancement

        self.model = SpectralMaskEnhancement.from_hparams(
            source="speechbrain/metricgan-plus-voicebank",
            savedir="/tmp/speechbrain_metricgan_plus_voicebank",
        )

    def enhance(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        import torch
        import librosa

        if sample_rate != NATIVE_SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=NATIVE_SAMPLE_RATE)

        noisy = torch.from_numpy(audio).float().unsqueeze(0)  # (1, T)
        lengths = torch.tensor([1.0])
        with torch.no_grad():
            enhanced = self.model.enhance_batch(noisy, lengths=lengths)

        enhanced_np = enhanced.squeeze(0).cpu().numpy().astype(np.float32)
        if sample_rate != NATIVE_SAMPLE_RATE:
            enhanced_np = librosa.resample(enhanced_np, orig_sr=NATIVE_SAMPLE_RATE, target_sr=sample_rate)
        return enhanced_np
