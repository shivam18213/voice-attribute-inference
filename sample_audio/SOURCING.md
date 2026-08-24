# Sourcing sample audio

`synthetic_smoke_test.wav` in this folder is a synthesized harmonic tone
(with word-like on/off gaps, not continuous) used only to smoke-test the
pipeline's plumbing -- upload, decode, quality gate, response shape. It
is not real speech. In this repo's own testing it correctly triggers
`audio_quality: "degraded"` (the VAD doesn't fully recognize a pure tone
as speech) -- exactly the honest, non-overconfident behavior the quality
gate is designed for, but it means this file can't validate prediction
*accuracy*.

To evaluate real prediction quality, use actual speech:

1. **LibriSpeech (no signup required)**
   https://www.openslr.org/12/ -- download `dev-clean.tar.gz` (~337MB)
   or any smaller subset, extract, and pick any `.flac` file. Works
   directly with `/analyze` since ffmpeg decodes FLAC natively.

2. **Mozilla Common Voice**
   https://commonvoice.mozilla.org/en/datasets -- free, but requires
   accepting terms and a free account. Clips include self-reported
   age/gender metadata, useful for spot-checking accuracy against
   ground truth.

3. **VoxCeleb**
   https://www.robots.ox.ac.uk/~vgg/data/voxceleb/ -- requires signing
   an academic/research-use agreement.

4. **Record your own** with a phone voice-memo app and export as
   `.m4a` or `.wav` -- the service transcodes via ffmpeg regardless of
   input codec, so this works unmodified.

Run `python scripts/generate_sample_audio.py` to regenerate the
synthetic tone if needed, and `python scripts/smoke_test.py <path>` to
POST any of the above against a running instance.
