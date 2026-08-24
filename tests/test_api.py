"""
Exercises the full HTTP surface via FastAPI's TestClient. Uses the
heuristic model (fast, no network) as the pipeline's only model so this
suite runs identically offline and in CI -- it validates the API
contract and error handling, not model accuracy (see
test_wav2vec2_architecture.py for that).
"""
from __future__ import annotations

import io

from fastapi.testclient import TestClient

import app.main as main_module
from app.inference.heuristic_model import HeuristicAttributeModel
from app.inference.pipeline import InferencePipeline


def _client_with_heuristic_pipeline() -> TestClient:
    # Bypass the real lifespan (which tries to load the big model) and
    # inject a deterministic, fast pipeline instead.
    main_module.pipeline = InferencePipeline(primary_model=None, fallback_model=HeuristicAttributeModel())
    return TestClient(main_module.app)


def test_analyze_multipart_returns_contract_shape(low_pitch_wav_bytes):
    client = _client_with_heuristic_pipeline()
    files = {"file": ("clip.wav", io.BytesIO(low_pitch_wav_bytes), "audio/wav")}
    resp = client.post("/analyze", files=files, data={"contact_id": "abc-123"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["contact_id"] == "abc-123"
    assert body["gender"]["prediction"] in {"male", "female", "unknown"}
    assert 0.0 <= body["gender"]["confidence"] <= 1.0
    assert body["age_bracket"]["prediction"] in {"18-30", "31-45", "46-60", "60+", "unknown"}
    assert 0.0 <= body["age_bracket"]["confidence"] <= 1.0
    assert isinstance(body["processing_ms"], int)
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}


def test_analyze_generates_contact_id_when_omitted(low_pitch_wav_bytes):
    client = _client_with_heuristic_pipeline()
    files = {"file": ("clip.wav", io.BytesIO(low_pitch_wav_bytes), "audio/wav")}
    resp = client.post("/analyze", files=files)
    assert resp.status_code == 200
    assert len(resp.json()["contact_id"]) > 0


def test_analyze_raw_stream_body(low_pitch_wav_bytes):
    client = _client_with_heuristic_pipeline()
    resp = client.post(
        "/analyze?contact_id=raw-1",
        content=low_pitch_wav_bytes,
        headers={"content-type": "audio/wav"},
    )
    assert resp.status_code == 200
    assert resp.json()["contact_id"] == "raw-1"


def test_analyze_silence_returns_insufficient_and_unknown(silent_wav_bytes):
    client = _client_with_heuristic_pipeline()
    files = {"file": ("silence.wav", io.BytesIO(silent_wav_bytes), "audio/wav")}
    resp = client.post("/analyze", files=files)
    body = resp.json()
    assert body["audio_quality"] == "insufficient"
    assert body["gender"]["prediction"] == "unknown"
    assert body["gender"]["confidence"] == 0.0


def test_analyze_rejects_garbage_bytes():
    client = _client_with_heuristic_pipeline()
    files = {"file": ("not_audio.bin", io.BytesIO(b"this is not an audio file"), "application/octet-stream")}
    resp = client.post("/analyze", files=files)
    assert resp.status_code == 400


def test_analyze_rejects_empty_body():
    client = _client_with_heuristic_pipeline()
    resp = client.post("/analyze", content=b"", headers={"content-type": "audio/wav"})
    assert resp.status_code == 400


def test_healthz():
    client = _client_with_heuristic_pipeline()
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ws_analyze_streams_prediction(low_pitch_wav_bytes):
    import soundfile as sf

    client = _client_with_heuristic_pipeline()
    pcm, sr = sf.read(io.BytesIO(low_pitch_wav_bytes), dtype="int16")
    raw_pcm_bytes = pcm.tobytes()

    with client.websocket_connect(f"/ws/analyze?encoding=pcm_s16le&sample_rate={sr}") as ws:
        ws.send_bytes(raw_pcm_bytes)
        ws.send_text("END")
        result = ws.receive_json()

    assert result["gender"]["prediction"] in {"male", "female", "unknown"}
    assert result["audio_quality"] in {"good", "degraded", "insufficient"}
