# Voice Attribute Inference Submission

## Overview

This repository implements a FastAPI service for estimating caller
gender and age bracket from short speech audio. It supports both
`POST /analyze` for multipart/raw audio and `WS /ws/analyze` for
streaming PCM or G.711 mu-law frames. The response follows the required
contract with `contact_id`, prediction objects, confidence scores,
processing time, and an `audio_quality` flag.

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

## How To Submit

1. Push the private GitHub repository with Git LFS enabled.
2. Include this file, `README.md`, and `DESIGN_WRITEUP.md` as the main
   reviewer entry points.
3. Share the Docker image tag if using the model-included release image.
4. In the submission note, mention that sample audio files are included
   under `sample_audio/` and that the trained model weight is tracked
   through Git LFS.

Before pushing:

```bash
git lfs install
git status
git commit -m "Complete voice attribute inference service"
git push origin main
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

The primary model is `audeering/wav2vec2-large-robust-24-ft-age-gender`.
It was chosen because it directly targets the assignment: speech age
regression plus gender classification. Its published training data
includes aGender, Mozilla Common Voice, TIMIT, and VoxCeleb2. The model
outputs a continuous age estimate and gender probabilities over
`child`, `female`, and `male`; this API maps `child` to `unknown`
because the contract has no child category.

The fallback path uses openSMILE/librosa acoustic features, mainly pitch
statistics, to produce conservative gender estimates when the primary
model cannot load. Age is returned as `unknown` in the fallback because
acoustic-only age prediction is too unreliable for a useful API contract.

## Training Data

The base model already benefits from public datasets, including Mozilla
Common Voice and VoxCeleb2. I also added a reproducible fine-tuning
workflow using Mozilla Common Voice through the `common-voice-trainer`
Docker profile.

For local experimentation, the full English Common Voice archive was not
fully downloaded because it is about 88 GiB compressed. Instead, a
partial archive was used to extract metadata and available clips. From
that data, a balanced subset was prepared:

```text
datasets/common_voice/partial_train_balanced.tsv
female: 2000 clips
male: 2000 clips
total: 4000 clips
```

A small CPU-friendly proof run trained on 200 clips and saved a local
checkpoint at:

```text
models/common-voice-small-age-gender
```

The trained checkpoint can be included through Git LFS because the
weight file is larger than GitHub's normal file limit. The raw Mozilla
audio archive and extracted clips are intentionally kept as local
artifacts because they are several gigabytes even for the partial
download. The repo includes the trainer code so the run can be
reproduced or scaled up:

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

Gender and age inference from voice is probabilistic and should be used
as a personalization signal, not as ground truth. Accuracy can degrade
on noisy, old, compressed, accented, or out-of-domain recordings. The
current confidence values are useful operational signals but are not
fully calibrated probabilities. For production, I would collect labeled
logistics-call samples, tune confidence/quality thresholds against that
domain, and return `unknown` more aggressively for degraded audio.

The primary model weights are non-commercial (`CC BY-NC-SA 4.0`), so a
commercial deployment should use a licensed model or an internally
trained permissive checkpoint. Optional pyannote VAD requires a Hugging
Face token and accepted model terms.

## Scaling Plan

For 1,000 concurrent calls, I would keep FastAPI ingestion stateless and
horizontally scaled, keep WebSocket sessions sticky at the load balancer,
and send inference to a separate GPU-backed service using dynamic
batching through Triton or TorchServe. Autoscaling should be based on
p99 latency and inference queue depth rather than only CPU utilization.
