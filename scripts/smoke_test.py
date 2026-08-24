"""
End-to-end smoke test against a *running* instance (e.g. after
`docker compose up`). Exercises the real HTTP path, not the in-process
TestClient used by the pytest suite.

Usage:
    python scripts/smoke_test.py [path/to/audio.wav] [--url http://localhost:8000/analyze]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import httpx

DEFAULT_AUDIO = Path(__file__).resolve().parent.parent / "sample_audio" / "synthetic_smoke_test.wav"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_path", nargs="?", default=str(DEFAULT_AUDIO))
    parser.add_argument("--url", default="http://localhost:8000/analyze")
    args = parser.parse_args()

    audio_path = Path(args.audio_path)
    if not audio_path.exists():
        print(f"Audio file not found: {audio_path}", file=sys.stderr)
        return 1

    with audio_path.open("rb") as f:
        files = {"file": (audio_path.name, f, "audio/wav")}
        data = {"contact_id": "smoke-test-0001"}
        resp = httpx.post(args.url, files=files, data=data, timeout=30.0)

    print(f"Status: {resp.status_code}")
    print(resp.text)

    resp.raise_for_status()
    body = resp.json()
    for key in ("contact_id", "gender", "age_bracket", "processing_ms", "audio_quality"):
        assert key in body, f"Response missing expected field: {key}"
    print("OK: response matches the expected contract shape.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
