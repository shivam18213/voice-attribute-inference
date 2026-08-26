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
flowchart TD
    A["Client: HTTP POST /analyze<br/>or WebSocket /ws/analyze"] --> B[FastAPI ingress]
    B --> C{Content-Type}
    C -->|multipart or raw bytes| D["ffmpeg pipe decode<br/>-> 16kHz mono float32"]
    C -->|WS PCM / mu-law chunks| E["Streaming buffer<br/>+ codec decode"]
    D --> F["Tier 1: webrtcvad + SNR<br/>+ clipping (always, ~ms)"]
    E --> F
    F -->|good| K
    F -->|insufficient| G["Return unknown/unknown"]
    F -->|degraded, ambiguous| T2

    subgraph T2 ["Tier 2: only for ambiguous audio"]
        direction TB
        P["pyannote VAD re-check<br/>(if HF token configured)"] --> S
        S["SpeechBrain MetricGAN+<br/>denoise + re-check"] --> W
        W["whisper-tiny<br/>no-speech tie-break"]
    end
    T2 -->|resolved good/insufficient/degraded| K

    K{Primary model loaded?}
    K -->|yes| I["wav2vec2 age/gender model"]
    K -->|no / error| J["openSMILE/librosa<br/>pitch heuristic"]
    I --> L["Confidence calibration<br/>+ quality discount"]
    J --> L
    L --> M[JSON response]
    G --> M
```

Each Tier 2 component is optional. If a token is missing, a model cannot
download, or a component fails to load, the service keeps running and
uses the next available path.

- **Ingestion** (`app/audio/ingestion.py`, `app/audio/codecs.py`): ffmpeg
  over OS pipes decodes any container/codec (wav, mp3, ogg/opus, m4a,
  AMR, G.711) for the HTTP path; a small numpy G.711 mu-law decoder and
  raw-PCM path handle headerless WebSocket streaming frames.
- **Tier 1 quality gate** (`app/audio/quality.py`): WebRTC VAD speech
  ratio + an energy-contrast SNR proxy + clipping detection decide
  `good` / `degraded` / `insufficient` before any model runs.
- **Tier 2 escalation** (`app/inference/pipeline.py`, `app/audio/
  vad_pyannote.py`, `enhancement.py`, `quality_confirm_whisper.py`):
  only reached for `degraded` audio -- see Tool Selection Rationale for
  why each tool's role is scoped this way.
- **Inference** (`app/inference/`): a primary pretrained transformer
  model with an openSMILE/librosa-backed acoustic heuristic fallback.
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

### Fine-tuning with Common Voice

The base model was already trained on public speech datasets including
Mozilla Common Voice, VoxCeleb2, TIMIT, and aGender. I added a small
trainer so the model can be adapted with local data. By default it
freezes the Wav2Vec2 encoder and trains the age/gender heads, which is
much more practical on CPU.

For a full run, download Mozilla Common Voice from Mozilla Data
Collective and place the extracted English dataset like this:

```text
datasets/common_voice/en/validated.tsv
datasets/common_voice/en/clips/*.mp3
```

For this assessment I used a smaller local run. I requested the Mozilla
Data Collective download URL, stopped the large English archive early,
extracted the metadata and clips that were available, then built a
balanced subset:

```text
datasets/common_voice/partial_train_balanced.tsv
female: 2000 clips
male: 2000 clips
total: 4000 clips
```

A small proof-of-training run used 200 clips on CPU and wrote:

```text
models/common-voice-small-age-gender
```

The held-out slice for that tiny run was 19/20 correct for gender. I
would not treat that as a real accuracy number; it is just a quick check
that the training and evaluation path works.

Train a local checkpoint from a prepared Common Voice TSV:

```bash
docker compose --profile train build common-voice-trainer
docker compose --profile train run --rm common-voice-trainer \
  --tsv datasets/common_voice/partial_train_balanced.tsv \
  --clips-dir datasets/common_voice/partial/cv-corpus-26.0-2026-06-12/en/clips \
  --output-dir models/common-voice-small-age-gender \
  --max-rows 200 \
  --epochs 1 \
  --batch-size 1 \
  --age-loss-weight 0.0
```

For a larger run, raise `--max-rows` toward the full balanced subset or
remove it entirely. On a GPU machine, add `--device cuda` and optionally
`--unfreeze-encoder`.

Run the API with the trained model:

```bash
VOICEATTR_MODEL_NAME=/models/common-voice-small-age-gender docker compose up --build
```

`datasets/` and `models/` are ignored by Git and excluded from the API
image. The Compose file mounts `./models` into the API container at
`/models`, so trained checkpoints can be swapped without rebuilding the
image.

For submission, the small balanced training manifest and trained
checkpoint metadata are included in the repo:

```text
datasets/common_voice/partial_train_balanced.tsv
models/common-voice-small-age-gender/
```

The large checkpoint weight is tracked with Git LFS:

```text
models/common-voice-small-age-gender/model.safetensors
```

Install Git LFS before cloning/pushing this repository with model
artifacts:

```bash
brew install git-lfs
git lfs install
```

The raw Mozilla audio clips and partial archive are not committed. They
are several gigabytes and can be recreated from Mozilla Data Collective
if the fine-tuning run needs to be repeated.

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

### Enabling Tier 2 (optional)

Tier 2 runs without any setup for SpeechBrain and Whisper (public
weights, downloaded on first use); pyannote's VAD needs an extra step
since its models are gated:

```bash
# 1. accept terms at https://hf.co/pyannote/segmentation
# 2. create a token at https://hf.co/settings/tokens
export VOICEATTR_HF_TOKEN=hf_...   # or HF_TOKEN, either is read
```

Any Tier 2 component can be disabled independently if you'd rather
trade accuracy-on-noisy-audio for a smaller image / faster cold start:

```bash
export VOICEATTR_ENABLE_PYANNOTE_VAD=false
export VOICEATTR_ENABLE_SPEECH_ENHANCEMENT=false
export VOICEATTR_ENABLE_WHISPER_CONFIRMATION=false
```

| Endpoint | Description |
|---|---|
| `POST /analyze` | Multipart `file` field, or raw audio bytes as the body. Optional `contact_id` (form field, `?contact_id=`, or `X-Contact-Id` header). |
| `WS /ws/analyze` | Query params: `encoding` (`pcm_s16le` default, or `mulaw`), `sample_rate` (default 8000), `contact_id`. Send binary frames; send text `"END"` to flush and close. |
| `GET /healthz` | Liveness, plus which of the primary model / pyannote VAD / SpeechBrain enhancer / Whisper confirmer actually loaded. |
| `GET /metrics` | Prometheus counters/histograms. |

## Tool selection rationale

The suggested tools are used where they fit the pipeline. I kept their
roles narrow so the common path stays simple and fast:

| Tool | Role in this repo |
|---|---|
| **FastAPI** | The API layer. Async-native, first-class WebSocket support, Pydantic validation matching the contract exactly. |
| **ffmpeg** | Container/codec decoding for the HTTP path -- widest telephony codec coverage of anything here, run over OS pipes so audio never touches disk. |
| **librosa** | Resampling throughout, and the tested pitch-tracking fallback inside the heuristic model when openSMILE isn't available. |
| **openSMILE** | Feature source for the fallback gender heuristic. It runs locally and does not need a model download. |
| **pyannote.audio** | Optional neural VAD pass for degraded audio. It is gated on Hugging Face, so the service treats it as best-effort. |
| **SpeechBrain** | Optional denoising step for degraded audio. |
| **Whisper** (tiny) | Optional no-speech confirmation when the cheaper VAD checks are still uncertain. |
| **Mozilla Common Voice** | Used for the fine-tuning path and as part of the primary model's training provenance. |
| **VoxCeleb** | Part of the primary model's training provenance; useful future eval source if access is available. |

## Design decisions & model choice rationale

**Primary model: `audeering/wav2vec2-large-robust-24-ft-age-gender`.**
I chose it because it is already trained for speech age regression and
gender classification on Common Voice, VoxCeleb2, TIMIT, and aGender.
It outputs age as a 0-1 value (multiply by 100 for years) and gender
probabilities over `[child, female, male]`. The API maps `child` to
`unknown` because the assignment contract only allows adult buckets.

> **Licensing note:** these weights are **CC BY-NC-SA 4.0
> (non-commercial)**. That's fine for this evaluation/prototype, but a
> commercial deployment needs either a commercial license from
> audEERING, or a model trained in-house / on permissively-licensed
> data. The heuristic fallback below has no such restriction.

**Fallback: openSMILE/librosa pitch heuristic for gender only.** Used
when the primary model can't load (no network to fetch weights, GPU
unavailable and CPU would blow the latency budget) or throws at
inference time. This is the "hybrid pipeline" the brief suggests, and
it's what makes the reliability requirement real rather than
aspirational: the service was live-tested with the primary model
unavailable (this sandbox has no route to huggingface.co) and correctly
served fallback predictions the whole time. Age is *not* estimated by
the fallback -- acoustic-only age estimation is unreliable enough that
returning `unknown` is more honest than a low-confidence guess.

**Tier 2 escalation (pyannote / SpeechBrain / Whisper), scoped to
ambiguous audio only.** These tools are useful, but they are too
expensive to run on every request. The service only uses them when the
cheap quality check returns `degraded`, and it stops as soon as one step
has enough signal.

**ffmpeg over OS pipes, not temp files.** Handles the widest range of
telephony/compressed codecs (G.711, AMR, Opus, mp3, ...) robustly, and
never touches disk -- see Privacy below.

**FastAPI + thread-offloaded inference.** Async-native with first-class
WebSocket support; `run_in_threadpool` keeps CPU-bound model inference
from blocking the event loop, so the service stays responsive under
concurrent load on a single process.

## Privacy & data handling

- Audio is processed **entirely in memory**. Uploaded bytes are decoded
  via an ffmpeg subprocess over OS pipes (`pipe:0`/`pipe:1`) -- never
  written to a temp file or disk.
- Uploaded bytes and decoded PCM buffers are dropped as soon as the
  request finishes. Python cannot guarantee an immediate memory wipe,
  but the service does not persist caller audio.
- **No audio, decoded PCM, or audio-derived embeddings are ever
  logged**, stored, or sent to a third party. Logs contain only request
  metadata: `contact_id`, quality flag, timings, which model served the
  request. **All inference runs on-box against locally-loaded models --
  audio itself never leaves the service boundary**, including for the
  Tier 2 components (pyannote/SpeechBrain/Whisper download weights once
  at startup, then run locally like the primary model; no per-request
  network calls carry audio anywhere).
- Using pyannote's VAD requires a personal Hugging Face account and
  access token (see Quickstart). That token authenticates a one-time
  model download at startup -- it is never transmitted with call audio,
  and the component is entirely optional if that account/token
  requirement is a blocker in your environment.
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
- **Best-effort startup:** the primary model, pyannote VAD, SpeechBrain
  enhancer, and Whisper confirmer each log whether they loaded, were
  disabled, or were unavailable. The service can still start with a
  reduced set of components.
- **Startup warmup:** the fallback model's first call pays a ~1.4s
  one-time numba JIT-compilation cost (measured on this hardware). The
  service now runs a throwaway prediction during startup so that cost
  never lands on a real caller -- verified before/after with a live
  server (1623ms -> 247ms on the first real request).
- **Structured logs:** JSON via `python-json-logger`, one line per
  request with quality, timings, which model served it, and the Tier 2
  escalation trail when one ran.
- **Metrics:** `GET /metrics` exposes Prometheus counters
  (`voiceattr_requests_total` by quality/model) and a latency histogram.
- **Health check:** `GET /healthz` reports liveness and which of the
  four optional-to-load components are actually active right now.

## Testing & verification

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pytest -v
```

The test suite covers codec helpers, the quality gate, the heuristic
fallback, the API contract, WebSocket streaming, sample audio uploads,
the Wav2Vec2 model head shape, Common Voice dataset parsing, and Tier 2
orchestration with stub components.

openSMILE was exercised locally. pyannote, SpeechBrain, and Whisper
were wired as optional components and covered through orchestration
tests; their real-world value should still be measured on noisy
logistics-call recordings.

**Smoke test against a live instance:**

```bash
docker compose up -d
python scripts/smoke_test.py sample_audio/synthetic_smoke_test.wav
```

Sample clips are included under `sample_audio/` for smoke testing across
WAV, M4A, and OGG inputs. `tests/test_api.py` uploads the small bundled
sample files and verifies the API response contract. See
`sample_audio/SOURCING.md` for sourcing notes.

On this machine, the fast path measured roughly 190-240ms for a 4s
clip. I would separately load-test the Tier 2 path before treating the
500ms target as guaranteed for degraded audio.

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
- **Model & toolkit licensing/access, three separate constraints:**
  the primary model's weights are **CC BY-NC-SA 4.0** (non-commercial);
  the **openSMILE toolkit** is free for research/education but a
  commercial product needs a separate license from audEERING; **pyannote's
  VAD models are gated** on Hugging Face (free, but requires an account,
  accepting terms, and a token -- not a frictionless anonymous download
  like the others). SpeechBrain (Apache-2.0) and Whisper (MIT) have
  neither constraint. See Design Decisions above.
- **Three real forward-compatibility bugs were caught and fixed during
  build**, worth knowing about if you bump dependencies:
  `transformers>=5` breaks this model's 2023-era custom-head
  `init_weights()` pattern (pin `<5`); `setuptools` is removing
  `pkg_resources`, which the unmaintained `webrtcvad` package still
  imports at load time (pin `setuptools<81`); and `pyannote.audio` 4.x
  renamed `use_auth_token=` to `token=` versus what most existing
  tutorials still show (fixed in `vad_pyannote.py` -- re-check if you
  bump that pin, this library moves fast).
- **Tier 2's real-world accuracy and latency are unverified in this
  build.** This sandbox has no route to Hugging Face or OpenAI's model
  CDN, so pyannote/SpeechBrain/Whisper were validated at the
  import/orchestration level (see Testing above) but never actually run
  against real noisy audio here. Before relying on Tier 2 in production:
  confirm it actually improves accuracy on real logistics-floor
  recordings (not just that it loads), and load-test its latency
  contribution -- three more model forward passes on the escalation
  path is a real cost that this build could only estimate, not measure.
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
