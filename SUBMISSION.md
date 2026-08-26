# Voice Attribute Inference Submission

## Overview

This is a FastAPI service that estimates caller gender and age bracket
from short speech clips. It has a normal HTTP endpoint,
`POST /analyze`, and a streaming WebSocket endpoint, `WS /ws/analyze`.
The response follows the assignment contract: `contact_id`, gender,
age bracket, confidence scores, processing time, and `audio_quality`.

## How To Run

```bash
docker compose up --build
```

Then test the API:

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@sample_audio/synthetic_smoke_test.wav;type=audio/wav" \
  -F "contact_id=test-123"
```

Health and metrics:

```bash
curl http://localhost:8000/healthz
curl -L http://localhost:8000/metrics
```

## Submission Notes

The best reviewer entry point is this file. `README.md` has the full
setup and API details, and `DESIGN_WRITEUP.md` contains the short design
write-up requested in the prompt.

The trained model weight is stored with Git LFS. Sample clips are
included under `sample_audio/`, and the Docker Hub image includes the
small fine-tuned checkpoint.

Useful commands:

```bash
git lfs install
docker compose up --build
docker run -p 8000:8000 shivam18213/voice-attribute-inference:latest
```

## Assignment Coverage

| Requirement | Implementation |
|---|---|
| Audio ingestion | ffmpeg decodes WAV, MP3, OGG/Opus, M4A, AMR, G.711, and other common codecs in memory. |
| Streaming/chunked input | `WS /ws/analyze` accepts raw `pcm_s16le` or `mulaw` chunks and emits predictions as windows complete. |
| Attribute inference | Primary Wav2Vec2 age/gender model with openSMILE/librosa fallback. |
| Noisy logistics audio | WebRTC VAD, SNR, clipping, duration checks, optional pyannote/SpeechBrain/Whisper escalation. |
| REST API | `POST /analyze` accepts multipart uploads or raw request bodies. |
| Reliability | Clear 400/413 errors, fallback model path, startup warmup, health check. |
| Observability | Structured JSON logs, request timing, model-used field, Prometheus metrics. |
| Containerization | Dockerfile and `docker-compose.yml`; `docker compose up --build` starts the service. |
| Privacy | Audio is decoded through pipes, processed in memory, never logged or persisted. |
| Evaluation/training | Dockerized Mozilla Common Voice training flow and tests for dataset parsing/model plumbing. |
| Sample audio | WAV, M4A, and OGG sample clips are included under `sample_audio/` and covered by API tests. |

## Model Choice

I used `audeering/wav2vec2-large-robust-24-ft-age-gender` as the primary
model because it already solves the same task: speech age regression and
gender classification. Its published training data includes aGender,
Mozilla Common Voice, TIMIT, and VoxCeleb2. The model returns age as a
continuous value and gender probabilities over `child`, `female`, and
`male`; this API maps `child` to `unknown` because the required contract
does not include a child category.

There is also an openSMILE/librosa fallback. It uses pitch-related
features for a conservative gender estimate if the transformer cannot
load. The fallback does not guess age, because age from simple acoustic
features is too noisy to be useful.

## Training Data

The base model already uses public speech datasets, including Mozilla
Common Voice and VoxCeleb2. I added a reproducible fine-tuning workflow
around Mozilla Common Voice through the `common-voice-trainer` Docker
profile.

The full English Common Voice archive is about 88 GiB compressed, which
is too large for a quick local run. I used a partial download, extracted
the available metadata and clips, and prepared a balanced subset:

```text
datasets/common_voice/partial_train_balanced.tsv
female: 2000 clips
male: 2000 clips
total: 4000 clips
```

A small CPU-friendly run trained on 200 clips and saved this checkpoint:

```text
models/common-voice-small-age-gender
```

The checkpoint is tracked with Git LFS because the weight file is larger
than GitHub's normal file limit. The raw Mozilla audio archive and
extracted clips are kept local because they are several gigabytes. The
trainer code is included so the same run can be repeated or scaled up:

```bash
docker compose --profile train run --rm common-voice-trainer \
  --tsv datasets/common_voice/partial_train_balanced.tsv \
  --clips-dir datasets/common_voice/partial/cv-corpus-26.0-2026-06-12/en/clips \
  --output-dir models/common-voice-small-age-gender \
  --max-rows 200 \
  --epochs 1 \
  --batch-size 1 \
  --age-loss-weight 0.0
```

To run with a trained local checkpoint:

```bash
VOICEATTR_MODEL_NAME=/models/common-voice-small-age-gender docker compose up --build
```

## Known Limitations

Gender and age from voice should be treated as estimates, not facts.
Accuracy can drop on noisy, old, compressed, accented, or out-of-domain
recordings. The confidence values are useful for routing and product
logic, but they are not fully calibrated probabilities. In production I
would collect labeled logistics-call samples, tune thresholds on that
data, and return `unknown` more often for degraded audio.

The primary model weights are non-commercial (`CC BY-NC-SA 4.0`), so a
commercial deployment should use a licensed model or an internally
trained permissive checkpoint. Optional pyannote VAD requires a Hugging
Face token and accepted model terms.

## Scaling Plan

For 1,000 concurrent calls, I would keep FastAPI ingestion stateless,
make WebSocket sessions sticky at the load balancer, and move inference
to a separate GPU-backed service with dynamic batching. I would scale on
p99 latency and inference queue depth rather than only CPU utilization.
