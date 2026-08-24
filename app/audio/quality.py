"""
Heuristic audio-quality gate. Decides whether decoded audio is trustworthy
enough for a prediction, and by how much to discount confidence otherwise.

Thresholds here are reasonable starting points for noisy logistics
environments (trucks, warehouses, road noise) but are NOT calibrated
against real production recordings -- see README known limitations.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import webrtcvad


def compute_vad_speech_ratio(
    audio: np.ndarray, sample_rate: int, frame_ms: int = 30, aggressiveness: int = 2
) -> float:
    if sample_rate not in (8000, 16000, 32000, 48000):
        # webrtcvad only supports these rates; callers are expected to have
        # resampled already, but guard defensively rather than raise.
        return 0.0
    vad = webrtcvad.Vad(aggressiveness)
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    frame_bytes = int(sample_rate * frame_ms / 1000) * 2
    n_frames = len(pcm16) // frame_bytes
    if n_frames == 0:
        return 0.0
    speech_frames = sum(
        1
        for i in range(n_frames)
        if vad.is_speech(pcm16[i * frame_bytes : (i + 1) * frame_bytes], sample_rate)
    )
    return speech_frames / n_frames


def estimate_snr_db(audio: np.ndarray, frame_size: int = 400) -> float:
    """Rough SNR proxy: gap between the loud (90th pct) and quiet (10th
    pct) frame energies. Not a true noise-floor SNR, but cheap, fast, and
    tracks the noisy-vs-clean distinction well enough to gate on.
    """
    n_frames = len(audio) // frame_size
    if n_frames < 2:
        return float("-inf")
    frames = audio[: n_frames * frame_size].reshape(n_frames, frame_size)
    energies_db = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    noise_floor = np.percentile(energies_db, 10)
    signal_level = np.percentile(energies_db, 90)
    return float(signal_level - noise_floor)


def detect_clipping_ratio(audio: np.ndarray, threshold: float = 0.99) -> float:
    return float(np.mean(np.abs(audio) >= threshold))


def assess_quality(audio: np.ndarray, sample_rate: int, settings) -> tuple[str, dict[str, Any]]:
    duration_sec = len(audio) / float(sample_rate) if sample_rate else 0.0
    metrics: dict[str, Any] = {"duration_sec": duration_sec}

    if duration_sec < settings.min_duration_sec:
        metrics["reason"] = "duration_too_short"
        return "insufficient", metrics

    speech_ratio = compute_vad_speech_ratio(audio, sample_rate)
    snr_db = estimate_snr_db(audio)
    clip_ratio = detect_clipping_ratio(audio)
    metrics.update(speech_ratio=speech_ratio, snr_db=snr_db, clipping_ratio=clip_ratio)

    if speech_ratio < 0.1:
        metrics["reason"] = "no_speech_detected"
        return "insufficient", metrics

    if snr_db < settings.quality_snr_degraded_db or clip_ratio > 0.05:
        metrics["reason"] = "low_snr_or_clipping"
        return "degraded", metrics

    if snr_db < settings.quality_snr_good_db or speech_ratio < 0.4:
        metrics["reason"] = "borderline_snr_or_speech_ratio"
        return "degraded", metrics

    return "good", metrics
