# Design Write-up

This service is tiered so accuracy tools only get paid for on audio
that actually needs them. Tier 1 (webrtcvad + an SNR/clipping proxy)
gates every request in milliseconds. Only genuinely ambiguous audio
escalates to Tier 2: pyannote's neural VAD re-checks speech presence,
SpeechBrain's MetricGAN+ denoises and re-checks, and whisper-tiny's
no-speech probability breaks remaining ties -- each skipped once a
prior step resolves things, and each independently optional so a
missing Hugging Face token or blocked network degrades to the next
step rather than failing the request. Attribute inference is
audEERING's wav2vec2-large-robust-24-ft-age-gender (jointly trained for
this exact task), backed by an openSMILE/librosa pitch heuristic when
the primary model or GPU isn't available -- verified live in this
network-restricted sandbox, where the fallback path served every
prediction end-to-end.

Given more time: fine-tune on real logistics-floor audio; measure
Tier 2's real latency under load instead of estimating it (unreachable
here too); and run a fairness evaluation across accents and non-binary
voices.

To reach 1,000 concurrent calls: split stateless FastAPI ingestion
(autoscaled) from a GPU-backed batching tier (Triton/TorchServe) for
the primary model and Tier 2 components, keep WebSocket session
affinity at the load balancer, and autoscale on p99 latency and queue
depth -- with escalation-only Tier 2, most traffic never touches the
expensive path at all.
