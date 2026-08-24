"""Prometheus counters/histograms, exposed at GET /metrics."""
from __future__ import annotations

from prometheus_client import Counter, Histogram

REQUEST_COUNT = Counter(
    "voiceattr_requests_total",
    "Total /analyze requests",
    ["audio_quality", "model_used"],
)

REQUEST_LATENCY_MS = Histogram(
    "voiceattr_request_latency_ms",
    "End-to-end request latency in milliseconds",
    buckets=(50, 100, 200, 300, 500, 750, 1000, 2000, 5000),
)


def record_request(latency_ms: int, quality: str, model_used: str) -> None:
    REQUEST_COUNT.labels(audio_quality=quality, model_used=model_used).inc()
    REQUEST_LATENCY_MS.observe(latency_ms)
