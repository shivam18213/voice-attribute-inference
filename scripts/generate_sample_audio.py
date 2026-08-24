"""
Generates a synthetic WAV file for basic pipeline smoke-testing (upload
-> decode -> quality gate -> API response shape). This is a synthesized
harmonic tone, NOT real speech, so it cannot validate prediction
accuracy -- see sample_audio/SOURCING.md for real speech samples.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

OUT_PATH = Path(__file__).resolve().parent.parent / "sample_audio" / "synthetic_smoke_test.wav"


def main() -> None:
    sr = 16000
    duration = 4.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    f0 = 140.0
    envelope = (np.sin(2 * np.pi * 1.2 * t) > -0.3).astype(np.float32)  # word-like pauses
    signal = (
        envelope
        * (
            0.25 * np.sin(2 * np.pi * f0 * t)
            + 0.10 * np.sin(2 * np.pi * 2 * f0 * t)
            + 0.05 * np.sin(2 * np.pi * 3 * f0 * t)
        )
        + 0.01 * np.random.RandomState(0).randn(len(t))
    ).astype(np.float32)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sf.write(OUT_PATH, signal, sr)
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
