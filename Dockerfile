# syntax=docker/dockerfile:1
FROM python:3.11-slim

# ffmpeg: container/codec decoding (Task 1: telephony/compressed audio).
# build-essential/python3-dev: webrtcvad compiles a small C extension.
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

# torch installed separately from the official CPU wheel index -- keeps
# the image to a CPU-only build (no CUDA libs) since VOICEATTR_DEVICE
# defaults to auto-detect-and-fall-back-to-cpu. Swap this line for a
# CUDA index (see README: Scaling) to deploy on GPU.
RUN pip install --no-cache-dir torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

ENV PYTHONUNBUFFERED=1 \
    VOICEATTR_LOG_LEVEL=INFO \
    VOICEATTR_DEVICE=auto

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
