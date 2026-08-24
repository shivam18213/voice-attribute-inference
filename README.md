# Voice Attribute Inference Service

Estimates a caller's gender and age bracket from a short audio clip,
built for noisy logistics call-center conditions (trucks, warehouses,
road noise). Accepts audio over HTTP (multipart or raw stream) or a
streaming WebSocket, and returns structured predictions with confidence
scores and an honest `audio_quality` flag.

```
POST /analyze
{
  "contact_id": "uuid",
  "gender": { "prediction": "male", "confidence": 0.87 },
  "age_bracket": { "prediction": "31-45", "confidence": 0.63 },
  "processing_ms": 142,
  "audio_quality": "good"
}
```

## Architecture

```mermaid
flowchart LR
    A["Client: HTTP POST /analyze<br/>or WebSocket /ws/analyze"] --> B[FastAPI ingress]
    B --> C{Content-Type}
    C -->|multipart or raw bytes| D["ffmpeg pipe decode<br/>-> 16kHz mono float32"]
    C -->|WS PCM / mu-law chunks| E["Streaming buffer<br/>+ codec decode"]
    D --> F["Quality gate<br/>VAD + SNR + clipping"]
    E --> F
    F -->|insufficient| G["Return unknown/unknown<br/>audio_quality=insufficient"]
    F -->|good / degraded| H{Primary model loaded?}
    H -->|yes| I[wav2vec2 age/gender model]
    H -->|no / error| J[Acoustic heuristic fallback]
    I --> K["Confidence calibration<br/>+ quality discount"]
    J --> K
    K --> L[JSON response]
    G --> L
```

- **Ingestion** (`app/audio/ingestion.py`, `app/audio/codecs.py`): ffmpeg
  over OS pipes decodes any container/codec (wav, mp3, ogg/opus, m4a,
  AMR, G.711) for the HTTP path; a small numpy G.711 mu-law decoder and
  raw-PCM path handle headerless WebSocket streaming frames.
- **Quality gate** (`app/audio/quality.py`): WebRTC VAD speech ratio +
  an energy-contrast SNR proxy + clipping detection decide `good` /
  `degraded` / `insufficient` before any model runs.
- **Inference** (`app/inference/`): a primary pretrained transformer
  model with a lightweight acoustic-heuristic fallback, orchestrated by
  `pipeline.py` (see Design Decisions below).
- **API** (`app/main.py`): FastAPI, async, CPU-bound inference offloaded
  to a thread pool so one slow request never blocks others.

## Quickstart

```bash
docker compose up --build
```

First run downloads the model weights (~1.2GB) from Hugging Face and
caches them in a named volume, so subsequent restarts are fast. No other
external dependency is required.

```bash
# multipart upload
curl -X POST http://localhost:8000/analyze \
  -F "file=@sample_audio/synthetic_smoke_test.wav;type=audio/wav" \
  -F "contact_id=abc-123"

# raw stream body (no multipart overhead)
curl -X POST "http://localhost:8000/analyze?contact_id=abc-123" \
  --data-binary @call.wav -H "Content-Type: audio/wav"

# health / metrics
curl http://localhost:8000/healthz
curl -L http://localhost:8000/metrics   # -L: the mount redirects to a trailing slash
```

WebSocket streaming (Python, `pip install websockets`):

```python
import asyncio, websockets

async def main():
    async with websockets.connect(
        "ws://localhost:8000/ws/analyze?encoding=pcm_s16le&sample_rate=8000"
    ) as ws:
        with open("call_8khz_mono_s16le.raw", "rb") as f:
            while chunk := f.read(3200):  # ~0.2s per frame
                await ws.send(chunk)
        await ws.send("END")
        print(await ws.recv())

asyncio.run(main())
```

### Local dev (without Docker)

```bash
apt-get install ffmpeg   # or brew install ffmpeg on macOS
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or a CUDA index for GPU
uvicorn app.main:app --reload
```

## API

| Endpoint | Description |
|---|---|
| `POST /analyze` | Multipart `file` field, or raw audio bytes as the body. Optional `contact_id` (form field, `?contact_id=`, or `X-Contact-Id` header). |
| `WS /ws/analyze` | Query params: `encoding` (`pcm_s16le` default, or `mulaw`), `sample_rate` (default 8000), `contact_id`. Send binary frames; send text `"END"` to flush and close. |
| `GET /healthz` | Liveness + whether the primary model loaded. |
| `GET /metrics` | Prometheus counters/histograms. |

## Design decisions & model choice rationale

**Primary model: `audeering/wav2vec2-large-robust-24-ft-age-gender`.**
Chosen because it's jointly trained for exactly this task (speech age
regression + 3-way gender classification) on Common Voice, VoxCeleb2,
TIMIT and aGender, so it needs no bespoke fine-tuning and ships as
public weights (satisfies the portability constraint). It outputs age
as a 0-1 value (×100 = years) and gender as probabilities over
`[child, female, male]`; "child" maps to `unknown` since the API
contract has no child category. Verified against the live model card
and its reference usage code (multiple independent sources converge on
the same I/O contract) rather than assumed from memory.

> **Licensing note:** these weights are **CC BY-NC-SA 4.0
> (non-commercial)**. That's fine for this evaluation/prototype, but a
> commercial deployment needs either a commercial license from
> audEERING, or a model trained in-house / on permissively-licensed
> data. The heuristic fallback below has no such restriction.

**Fallback: a librosa pitch (F0) heuristic for gender only.** Used when
the primary model can't load (no network to fetch weights, GPU
unavailable and CPU would blow the latency budget) or throws at
inference time. This is the "hybrid pipeline" the brief suggests, and
it's what makes the reliability requirement real rather than aspirational:
the service was live-tested with the primary model unavailable (this
sandbox has no route to huggingface.co) and correctly served fallback
predictions the whole time. Age is *not* estimated by the fallback --
acoustic-only age estimation is unreliable enough that returning
`unknown` is more honest than a low-confidence guess.

**ffmpeg over OS pipes, not temp files.** Handles the widest range of
telephony/compressed codecs (G.711, AMR, Opus, mp3, ...) robustly, and
never touches disk -- see Privacy below.

**webrtcvad for VAD.** Lightweight, no model download, battle-tested on
telephony-band audio, negligible latency cost. (It's an old,
unmaintained wrapper -- see Known Limitations for a real compatibility
issue this caused.)

**FastAPI + thread-offloaded inference.** Async-native with first-class
WebSocket support; `run_in_threadpool` keeps CPU-bound model inference
from blocking the event loop, so the service stays responsive under
concurrent load on a single process.

## Privacy & data handling

- Audio is processed **entirely in memory**. Uploaded bytes are decoded
  via an ffmpeg subprocess over OS pipes (`pipe:0`/`pipe:1`) -- never
  written to a temp file or disk.
- Uploaded bytes and decoded PCM buffers are dereferenced (`del`)
  immediately after use. Python's GC reclaims them promptly, though (as
  with any managed-memory runtime) we can't force an immediate,
  guaranteed wipe of RAM -- flagged here as a real limitation for
  high-assurance deployments, where a language with manual memory
  control would be preferred.
- **No audio, decoded PCM, or audio-derived embeddings are ever
  logged**, stored, or sent to a third party. Logs contain only request
  metadata: `contact_id`, quality flag, timings, which model served the
  request. All inference runs on-box against a locally-loaded model --
  audio never leaves the service boundary.
- Production recommendations (out of scope for this local
  docker-compose reference deployment): TLS/WSS termination in front of
  the service; a documented retention policy of "zero"; and legal review
  of applicable biometric/voice-data regulations (GDPR special-category
  data, CCPA/CPRA, Illinois-style biometric privacy statutes) given that
  gender/age are being inferred from voice -- including caller
  notification, similar to a standard call-recording disclosure.

## Reliability & observability

- **Error handling:** malformed/undecodable audio -> `400` with a clear
  message; empty payload -> `400`; oversized payload -> `413`; primary
  model exception at inference time -> automatic fallback, not a `500`;
  any other unhandled exception -> generic `500` (no internals leaked)
  plus a server-side log entry.
- **Startup warmup:** the fallback model's first call pays a ~1.4s
  one-time numba JIT-compilation cost (measured on this hardware). The
  service now runs a throwaway prediction during startup so that cost
  never lands on a real caller -- verified before/after with a live
  server (1623ms -> 247ms on the first real request).
- **Structured logs:** JSON via `python-json-logger`, one line per
  request with quality, timings, and which model served it.
- **Metrics:** `GET /metrics` exposes Prometheus counters
  (`voiceattr_requests_total` by quality/model) and a latency histogram.
- **Health check:** `GET /healthz` reports liveness and whether the
  primary model is loaded (vs. running fallback-only).

## Testing & verification

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pytest -v
```

25 tests, all passing in this repo's own CI-equivalent run:
audio codecs (PCM/mu-law round-trips, resampling), the quality gate
(SNR ranking, clipping, VAD-based insufficient/short-clip detection),
the heuristic model (pitch-based gender on synthetic low/high-pitch
tones), the full API contract via `TestClient` (multipart, raw stream,
error cases, a real WebSocket round-trip), and the wav2vec2 model's
custom head against a tiny randomly-initialized config (validates our
architecture/forward-pass code without requiring the real ~1.2GB
weights, which aren't reachable from every environment -- including the
sandbox this was built in).

**Smoke test against a live instance:**

```bash
docker compose up -d
python scripts/smoke_test.py sample_audio/synthetic_smoke_test.wav
```

See `sample_audio/SOURCING.md` for real speech samples (the bundled
file is a synthetic tone -- good for pipeline plumbing, not accuracy).

**Measured on this hardware** (modest CPU, fallback model, after
warmup): steady-state end-to-end latency ~190-240ms for a 4s clip --
comfortably under the 500ms target. The primary transformer model on
CPU will likely be slower; see Scaling below.

## Known limitations

- **Accuracy & bias.** Gender/age inference from voice is probabilistic
  and can misclassify -- especially transgender/gender-nonconforming
  speakers whose voice doesn't align with a binary-taxonomy training
  assumption, children/adolescents, heavy accents or underrepresented
  languages, and telephony-band (8kHz) audio that discards information
  the model may benefit from. This should inform aggregate analytics,
  not drive decisions about a specific individual.
- **Age brackets are inherently less reliable than gender** from
  acoustics alone. Treat the confidence score as a rough usefulness
  signal, not a calibrated probability, especially near a bracket edge
  -- it's derived from distance-to-boundary, not a native uncertainty
  estimate.
- **Quality thresholds are heuristic starting points**, not calibrated
  against real logistics-floor recordings. Re-tune `VOICEATTR_QUALITY_*`
  against production audio before trusting the good/degraded boundary.
  Confirmed in this repo's own testing: a synthetic tone with realistic
  word-like pauses still reads as `degraded`, since a pure tone isn't
  spectrally speech-like enough for the VAD -- the gate is conservative
  by design, which is the right failure direction here.
- **Model licensing.** The reference weights are CC BY-NC-SA 4.0 --
  non-commercial. See Design Decisions above.
- **Two real forward-compatibility bugs were caught and fixed during
  build**, both worth knowing about if you bump dependencies:
  `transformers>=5` breaks this model's 2023-era custom-head
  `init_weights()` pattern (pin `<5`); `setuptools` is removing
  `pkg_resources`, which the unmaintained `webrtcvad` package still
  imports at load time (pin `setuptools<81`, or replace `webrtcvad`
  with a maintained VAD if this drags on).
- **CPU-only inference on the primary model** may exceed the 500ms
  target on modest hardware -- GPU or a quantized/ONNX export is
  recommended for a hard latency SLO (see Scaling).

## Scaling to 1,000 concurrent calls

See `DESIGN_WRITEUP.md` for the required 200-word summary. In slightly
more detail: split the stateless FastAPI ingestion tier (horizontally
autoscaled, e.g. Kubernetes HPA) from a GPU-backed inference tier
running dynamic batching (Triton Inference Server or TorchServe) so GPU
throughput isn't wasted on unbatched single-clip calls; keep WebSocket
connections sticky at the load balancer for session affinity; autoscale
on p99 latency and queue depth rather than raw CPU, since a
compute-bound inference tier and an I/O-bound streaming tier have very
different scaling signals. Nothing in this design requires shared state
between replicas -- no per-call caching, no session store -- so
horizontal scaling is otherwise straightforward.

## Repository / submission

This repo is git-initialized locally with an initial commit. To push it:

```bash
git remote add origin git@github.com:<you>/voice-attribute-inference.git
git branch -M main
git push -u origin main
```

(Or `gh repo create voice-attribute-inference --private --source=. --push`
if you have the GitHub CLI.)
