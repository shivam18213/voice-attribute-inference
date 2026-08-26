# Design Write-up

The service uses a tiered pipeline so the common path stays fast and
the expensive tools are reserved for ambiguous audio. HTTP uploads are
decoded by ffmpeg in memory, while WebSocket clients send raw PCM or
G.711 mu-law chunks. Tier 1 runs WebRTC VAD, SNR, duration, and clipping
checks to return `good`, `degraded`, or `insufficient`. Degraded audio
can escalate to pyannote VAD, SpeechBrain denoising, and Whisper
no-speech confirmation, but each component is optional and failure-tolerant.

For attributes, I chose audEERING's
`wav2vec2-large-robust-24-ft-age-gender` because it is already trained
for speech age regression and gender classification on aGender, Mozilla
Common Voice, TIMIT, and VoxCeleb2. A local openSMILE/librosa pitch
heuristic is available as a fallback when the transformer cannot load.
I also added a reproducible Mozilla Common Voice fine-tuning path: a
small balanced subset was extracted from the public dataset and used to
train the age/gender heads, with larger runs supported through the same
Docker trainer profile.

With more time, I would fine-tune on labeled logistics-call audio,
calibrate confidence thresholds by domain, and evaluate fairness across
accent, age, and non-binary speakers. To scale to 1,000 concurrent calls,
I would split stateless FastAPI ingress from a GPU-backed inference
tier using dynamic batching, keep WebSocket affinity at the load
balancer, and autoscale on p99 latency and inference queue depth.
