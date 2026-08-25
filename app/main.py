from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.audio.codecs import SUPPORTED_STREAM_ENCODINGS, decode_stream_chunk
from app.audio.ingestion import AudioDecodeError, decode_audio_bytes
from app.config import settings
from app.inference.heuristic_model import HeuristicAttributeModel
from app.inference.pipeline import InferencePipeline
from app.observability import metrics as obs_metrics
from app.observability.logging_config import configure_logging, get_logger
from app.schemas import AgeBracketPrediction, AnalyzeResponse, GenderPrediction
from app.ws_stream import StreamState

configure_logging(settings.log_level)
logger = get_logger("voiceattr")

pipeline: Optional[InferencePipeline] = None


def _warm_up(model, sample_rate: int) -> None:
    """Runs one throwaway prediction so JIT-compiled paths (numba, inside
    librosa's pitch tracker) pay their compilation cost at startup rather
    than on the first real caller. Best-effort: a warmup failure should
    never prevent the service from starting."""
    try:
        dummy = np.random.RandomState(0).randn(sample_rate).astype(np.float32) * 0.05
        model.predict(dummy, sample_rate)
    except Exception as exc:  # noqa: BLE001
        logger.warning("model_warmup_failed", extra={"error": str(exc)})


def _load_optional(name: str, loader, disabled_reason: str | None = None):
    """Shared best-effort loader for every Tier-2 component: disabled ->
    None with a log line; load failure -> None with a warning, never a
    crash. Mirrors the primary-model fallback pattern used throughout."""
    if disabled_reason:
        logger.info(f"{name}_disabled", extra={"reason": disabled_reason})
        return None
    try:
        component = loader()
        logger.info(f"{name}_loaded")
        return component
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"{name}_unavailable", extra={"error": str(exc)})
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline

    opensmile_features = _load_optional(
        "opensmile",
        lambda: __import__("app.audio.features_opensmile", fromlist=["OpenSmileFeatures"]).OpenSmileFeatures(),
    )
    fallback = HeuristicAttributeModel(opensmile_features=opensmile_features)
    _warm_up(fallback, settings.sample_rate)

    primary = None
    try:
        # Imported lazily so a missing/broken torch+transformers install
        # can never crash the service -- it just runs fallback-only.
        from app.inference.wav2vec2_model import Wav2Vec2AgeGenderModel

        primary = Wav2Vec2AgeGenderModel(settings.model_name, device=settings.device)
        _warm_up(primary, settings.sample_rate)
        logger.info(
            "primary_model_loaded",
            extra={"model": settings.model_name, "device": settings.device},
        )
    except Exception as exc:  # noqa: BLE001 - any load failure should degrade, not crash
        logger.warning(
            "primary_model_unavailable_using_heuristic_fallback",
            extra={"error": str(exc), "model": settings.model_name},
        )

    pyannote_vad = _load_optional(
        "pyannote_vad",
        lambda: __import__("app.audio.vad_pyannote", fromlist=["PyannoteVAD"]).PyannoteVAD(settings.hf_token),
        disabled_reason=(
            None if (settings.enable_pyannote_vad and settings.hf_token) else "disabled_or_no_hf_token"
        ),
    )
    speech_enhancer = _load_optional(
        "speech_enhancer",
        lambda: __import__("app.audio.enhancement", fromlist=["SpeechEnhancer"]).SpeechEnhancer(),
        disabled_reason=None if settings.enable_speech_enhancement else "disabled",
    )
    whisper_confirmer = _load_optional(
        "whisper_confirmer",
        lambda: __import__(
            "app.audio.quality_confirm_whisper", fromlist=["WhisperSpeechConfirmer"]
        ).WhisperSpeechConfirmer(settings.whisper_model_size),
        disabled_reason=None if settings.enable_whisper_confirmation else "disabled",
    )

    pipeline = InferencePipeline(
        primary_model=primary,
        fallback_model=fallback,
        pyannote_vad=pyannote_vad,
        speech_enhancer=speech_enhancer,
        whisper_confirmer=whisper_confirmer,
    )
    yield
    pipeline = None


app = FastAPI(
    title="Voice Attribute Inference Service",
    version="1.0.0",
    description="Estimates caller gender and age bracket from short audio clips.",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.error("unhandled_exception", extra={"path": str(request.url), "error": str(exc)})
    return JSONResponse(status_code=500, content={"detail": "Internal error processing audio"})


@app.get("/healthz")
async def healthz():
    if pipeline is None:
        return {"status": "starting"}
    return {
        "status": "ok",
        "primary_model_loaded": pipeline.primary_model is not None,
        "pyannote_vad_loaded": pipeline.pyannote_vad is not None,
        "speech_enhancer_loaded": pipeline.speech_enhancer is not None,
        "whisper_confirmer_loaded": pipeline.whisper_confirmer is not None,
    }


if settings.enable_metrics:
    from prometheus_client import make_asgi_app

    app.mount("/metrics", make_asgi_app())


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: Request):
    """
    Accepts EITHER:
      * multipart/form-data with a `file` field (+ optional `contact_id`), or
      * a raw audio byte stream as the request body (any codec ffmpeg can
        decode), with an optional contact id via the `X-Contact-Id` header
        or a `?contact_id=` query param.
    """
    t_start = time.perf_counter()
    content_type = request.headers.get("content-type", "")

    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is None:
            raise HTTPException(400, "Missing 'file' field in multipart form")
        raw = await upload.read()
        contact_id = form.get("contact_id") or str(uuid.uuid4())
    else:
        raw = await request.body()
        contact_id = (
            request.headers.get("x-contact-id")
            or request.query_params.get("contact_id")
            or str(uuid.uuid4())
        )

    if not raw:
        raise HTTPException(400, "Empty audio payload")
    if len(raw) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, "Audio payload too large")

    try:
        audio = decode_audio_bytes(raw, target_sr=settings.sample_rate)
    except AudioDecodeError as exc:
        logger.warning("audio_decode_failed", extra={"contact_id": contact_id, "error": str(exc)})
        raise HTTPException(400, f"Could not decode audio: {exc}")
    finally:
        del raw  # drop the uploaded bytes as soon as we no longer need them

    assert pipeline is not None
    # CPU-bound inference runs in a thread so it never blocks the event
    # loop from serving other concurrent calls.
    result, quality, model_ms, used_model, qmetrics = await run_in_threadpool(
        pipeline.run, audio, settings.sample_rate
    )
    del audio  # nothing from this request is persisted anywhere

    total_ms = int((time.perf_counter() - t_start) * 1000)
    obs_metrics.record_request(total_ms, quality, used_model)

    logger.info(
        "analyze_complete",
        extra={
            "contact_id": contact_id,
            "audio_quality": quality,
            "used_model": used_model,
            "processing_ms": total_ms,
            "model_ms": model_ms,
            "snr_db": qmetrics.get("snr_db"),
            "speech_ratio": qmetrics.get("speech_ratio"),
            "escalation": qmetrics.get("escalation"),
        },
    )

    return AnalyzeResponse(
        contact_id=contact_id,
        gender=GenderPrediction(prediction=result["gender"], confidence=result["gender_confidence"]),
        age_bracket=AgeBracketPrediction(
            prediction=result["age_bracket"], confidence=result["age_confidence"]
        ),
        processing_ms=total_ms,
        audio_quality=quality,
    )


@app.websocket("/ws/analyze")
async def ws_analyze(websocket: WebSocket):
    """
    Streaming counterpart to /analyze. Query params:
      encoding    "pcm_s16le" (default) or "mulaw"
      sample_rate source sample rate of the incoming frames (default 8000,
                  typical for telephony)
      contact_id  optional; a UUID is generated if omitted

    Client sends raw binary audio frames. Once ~target_duration_sec of
    audio has buffered, a prediction is sent back as JSON and the buffer
    resets for the next window. Sending the text message "END" flushes
    any partial buffer and closes the exchange.
    """
    await websocket.accept()
    contact_id = websocket.query_params.get("contact_id") or str(uuid.uuid4())
    encoding = websocket.query_params.get("encoding", "pcm_s16le")
    stream_sr = int(websocket.query_params.get("sample_rate", 8000))

    if encoding not in SUPPORTED_STREAM_ENCODINGS:
        await websocket.close(code=1003, reason=f"Unsupported encoding '{encoding}'")
        return

    state = StreamState(encoding=encoding, sample_rate=stream_sr)
    window_seconds = settings.target_duration_sec

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                state.add_chunk(message["bytes"])
            elif message.get("text") == "END":
                if state.buffered_seconds() > 0:
                    await _run_window(websocket, state, contact_id)
                break
            else:
                continue

            if state.buffered_seconds() >= window_seconds:
                await _run_window(websocket, state, contact_id)
    except WebSocketDisconnect:
        logger.info("ws_disconnect", extra={"contact_id": contact_id})
    finally:
        state.clear()


async def _run_window(websocket: WebSocket, state: StreamState, contact_id: str) -> None:
    t_start = time.perf_counter()
    try:
        audio = decode_stream_chunk(
            bytes(state.buffer), state.encoding, state.sample_rate, settings.sample_rate
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("ws_decode_failed", extra={"contact_id": contact_id, "error": str(exc)})
        state.clear()
        return

    assert pipeline is not None
    result, quality, model_ms, used_model, qmetrics = await run_in_threadpool(
        pipeline.run, audio, settings.sample_rate
    )
    total_ms = int((time.perf_counter() - t_start) * 1000)
    obs_metrics.record_request(total_ms, quality, used_model)

    await websocket.send_json(
        AnalyzeResponse(
            contact_id=contact_id,
            gender=GenderPrediction(prediction=result["gender"], confidence=result["gender_confidence"]),
            age_bracket=AgeBracketPrediction(
                prediction=result["age_bracket"], confidence=result["age_confidence"]
            ),
            processing_ms=total_ms,
            audio_quality=quality,
        ).model_dump()
    )
    state.clear()
