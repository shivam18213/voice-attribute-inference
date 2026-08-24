# Design Write-up

This service pairs a purpose-built pretrained model with a lightweight
fallback so it degrades gracefully instead of failing outright. The
primary model, audEERING's `wav2vec2-large-robust-24-ft-age-gender`, was
chosen because it's jointly trained for exactly this task (speech age
regression plus gender classification) on diverse corpora (Common Voice,
VoxCeleb2, TIMIT, aGender), so it needs no bespoke fine-tuning and ships
as public, downloadable weights, satisfying the portability constraint.
A librosa pitch-based heuristic backs it up when the model can't load or
GPU isn't available, so the API never hard-fails -- it returns "unknown"
with zero confidence instead of a silent guess.

Given more time, I'd fine-tune on real logistics-floor audio to correct
for the domain gap versus clean read-speech training data; add
lightweight speech enhancement ahead of the quality gate; smooth
predictions across a call with a sliding window instead of independent
chunks; and run a fairness evaluation across accents and non-binary
voices, since voice-based demographic inference is known to be biased.

To reach 1,000 concurrent calls, I'd split the stateless FastAPI
ingestion tier (horizontally autoscaled) from a GPU-backed inference
tier using dynamic batching (Triton/TorchServe), keep WebSocket session
affinity at the load balancer, and autoscale on p99 latency and queue
depth rather than CPU alone.
