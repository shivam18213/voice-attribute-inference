# Design Write-up

I built the service as a tiered pipeline because most calls should not
pay for the slow path. HTTP uploads go through ffmpeg and stay in memory.
The WebSocket endpoint accepts raw PCM or G.711 mu-law chunks. Before
running the attribute model, the service checks duration, speech ratio,
SNR, and clipping, then labels the audio as `good`, `degraded`, or
`insufficient`. If the clip is degraded, the pipeline can try pyannote
VAD, SpeechBrain denoising, and Whisper's no-speech signal, but each of
those pieces is optional so the API still works without extra tokens or
downloads.

For the main predictor I used audEERING's
`wav2vec2-large-robust-24-ft-age-gender`. It already targets this exact
task and was trained on aGender, Mozilla Common Voice, TIMIT, and
VoxCeleb2. I kept an openSMILE/librosa fallback for cases where the
transformer cannot load. I also added a Dockerized Mozilla Common Voice
fine-tuning path and trained a small local checkpoint from a balanced
male/female subset to show how the model can be adapted.

With more time, I would collect labeled logistics-call audio, tune the
quality thresholds on that data, and run a bias check across accents,
age ranges, and non-binary speakers. For 1,000 concurrent calls, I would
keep FastAPI as a stateless ingress tier and move model inference behind
a GPU-backed batching service such as Triton or TorchServe, scaling on
p99 latency and queue depth.
