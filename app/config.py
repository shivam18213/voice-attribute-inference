"""
Central configuration, overridable via environment variables prefixed
with VOICEATTR_ (e.g. VOICEATTR_DEVICE=cuda). See docker-compose.yml for
the defaults used in the reference deployment.
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VOICEATTR_")

    # Model
    model_name: str = "audeering/wav2vec2-large-robust-24-ft-age-gender"
    device: str = "auto"  # "auto" | "cpu" | "cuda"

    # Audio
    sample_rate: int = 16000
    min_duration_sec: float = 1.0
    target_duration_sec: float = 5.0
    max_upload_mb: int = 25

    # Quality thresholds (heuristic starting points -- recalibrate against
    # real logistics-floor recordings before trusting in production)
    quality_snr_good_db: float = 15.0
    quality_snr_degraded_db: float = 5.0

    # Optional, tiered quality/robustness components. All are best-effort:
    # if unavailable (no token, no network, load failure) the service
    # silently runs without them rather than failing -- same resilience
    # pattern as the primary/fallback model split. Each only runs on the
    # subset of requests where it earns its latency cost (see
    # inference/pipeline.py) so the common "good audio" case stays fast.
    enable_pyannote_vad: bool = True
    enable_speech_enhancement: bool = True
    enable_whisper_confirmation: bool = True
    # pyannote's VAD models are gated on Hugging Face: accept terms at
    # hf.co/pyannote/segmentation, then generate a token at
    # hf.co/settings/tokens. Standard HF env var name also respected.
    hf_token: str | None = None
    whisper_model_size: str = "tiny"

    # Ops
    log_level: str = "INFO"
    enable_metrics: bool = True


settings = Settings()
if settings.hf_token is None:
    import os

    settings.hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001 - torch may not be installed in fallback-only setups
        return "cpu"
