"""Pure (Webots-free) framing + JPEG sanity checks for the webcam preview stream.

Wire format (big endian), produced by liveness/webots_preview_sender.py:
    b"VGPV" + uint32 payload_length + payload   (payload = one JPEG)
"""

from __future__ import annotations

import struct

MAGIC = b"VGPV"
_HEADER = struct.Struct(">4sI")
HEADER_SIZE = _HEADER.size
MAX_PAYLOAD = 64 * 1024  # a 160x120 JPEG is ~5 KB; anything bigger is garbage

# Accepted preview size range (the Display is 320x240).
MIN_DIM, MAX_W, MAX_H = 8, 320, 240

_SOF_MARKERS = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def pack_frame(payload: bytes) -> bytes:
    return _HEADER.pack(MAGIC, len(payload)) + payload


class FrameBuffer:
    """Accumulates bytes and yields complete payloads; resyncs on garbage."""

    def __init__(self, max_payload: int = MAX_PAYLOAD) -> None:
        self._buf = bytearray()
        self._max = int(max_payload)
        self.resyncs = 0  # times garbage / a bad length forced a resync

    def reset(self) -> None:
        self._buf.clear()

    def feed(self, data: bytes) -> list[bytes]:
        self._buf.extend(data)
        out: list[bytes] = []
        while True:
            if not self._buf.startswith(MAGIC):
                idx = self._buf.find(MAGIC)
                if idx < 0:
                    # keep a possible partial magic at the tail, drop the rest
                    keep = len(MAGIC) - 1
                    if len(self._buf) > keep:
                        self.resyncs += 1
                        del self._buf[:-keep]
                    return out
                self.resyncs += 1
                del self._buf[:idx]
            if len(self._buf) < HEADER_SIZE:
                return out
            _, length = _HEADER.unpack_from(self._buf, 0)
            if length == 0 or length > self._max:
                self.resyncs += 1
                del self._buf[:1]  # not a real header: skip one byte, resync
                continue
            end = HEADER_SIZE + length
            if len(self._buf) < end:
                return out  # partial payload: wait for more
            out.append(bytes(self._buf[HEADER_SIZE:end]))
            del self._buf[:end]


def jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    """(width, height) from the JPEG SOF segment, or None if not a sane JPEG."""
    n = len(data)
    if n < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    pos = 2
    while pos + 4 <= n:
        if data[pos] != 0xFF:
            return None
        marker = data[pos + 1]
        if marker == 0xFF:  # fill byte
            pos += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:  # no-length markers
            pos += 2
            continue
        seglen = (data[pos + 2] << 8) | data[pos + 3]
        if seglen < 2:
            return None
        if marker in _SOF_MARKERS:
            if pos + 9 > n:
                return None
            h = (data[pos + 5] << 8) | data[pos + 6]
            w = (data[pos + 7] << 8) | data[pos + 8]
            return (w, h)
        pos += 2 + seglen
    return None


def valid_preview_jpeg(data: bytes) -> tuple[int, int] | None:
    """Dimensions if ``data`` is a complete JPEG of a plausible preview size."""
    if len(data) < 4 or data[-2] != 0xFF or data[-1] != 0xD9:  # missing EOI
        return None
    dims = jpeg_dimensions(data)
    if dims is None:
        return None
    w, h = dims
    if not (MIN_DIM <= w <= MAX_W and MIN_DIM <= h <= MAX_H):
        return None
    return dims
