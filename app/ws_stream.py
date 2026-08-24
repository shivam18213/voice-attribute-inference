"""In-memory buffering state for a single WebSocket streaming session.
Nothing here is ever persisted -- the buffer lives only as long as the
connection and is cleared after each inference window."""
from __future__ import annotations


class StreamState:
    def __init__(self, encoding: str, sample_rate: int):
        self.encoding = encoding
        self.sample_rate = sample_rate
        self.buffer = bytearray()

    def add_chunk(self, data: bytes) -> None:
        self.buffer.extend(data)

    def buffered_seconds(self) -> float:
        # mulaw is 1 byte/sample on the wire; pcm_s16le is 2 bytes/sample.
        bytes_per_sample = 1 if self.encoding == "mulaw" else 2
        return len(self.buffer) / bytes_per_sample / self.sample_rate

    def clear(self) -> None:
        self.buffer = bytearray()
