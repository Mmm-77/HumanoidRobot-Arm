"""Frame parser: extract fixed-size upload frames from a byte stream.

The lower computer sends UploadData_TypeDef frames (208 bytes) continuously.
Frame boundaries are detected by header byte (0x31 for upper body) at a fixed
208-byte interval. CRC verification is unreliable due to a firmware-level
DMA race condition, so we rely on header + frame size for synchronization.
"""

from __future__ import annotations

from typing import List, Optional

from .protocol import HEADER_UPLOAD_UPPER, UPLOAD_FRAME_SIZE


class ParserError(RuntimeError):
    """Raised when the byte stream cannot be parsed."""


class FrameParser:
    """Split a byte stream into fixed-size upload frames.

    Synchronizes on the upload header byte (0x31) at the correct frame
    interval. Once synchronized, frames are emitted at fixed 208-byte
    intervals without requiring CRC validation.
    """

    # Valid upload frame headers (upper body only for this application)
    _VALID_HEADERS: frozenset[int] = frozenset({HEADER_UPLOAD_UPPER, 0x41})

    def __init__(self, frame_size: int = UPLOAD_FRAME_SIZE) -> None:
        if frame_size <= 0:
            raise ValueError("frame_size must be positive")
        self._frame_size = frame_size
        self._buffer = bytearray()
        self._synced = False

    @property
    def buffered_bytes(self) -> int:
        return len(self._buffer)

    @property
    def is_synced(self) -> bool:
        """True once the parser has locked onto frame boundaries."""
        return self._synced

    def reset(self) -> None:
        """Clear the internal buffer (e.g. after a reconnect)."""
        self._buffer.clear()
        self._synced = False

    def feed(self, data: bytes) -> List[bytes]:
        """Feed raw bytes and return a list of complete frames.

        Before synchronization, the parser searches for a valid header byte
        that appears at the correct interval. Once synced, frames are emitted
        at ``frame_size`` boundaries.

        Args:
            data: Raw bytes received from the serial port.

        Returns:
            List of complete frames (each UPLOAD_FRAME_SIZE bytes).
        """
        self._buffer.extend(data)
        frames: List[bytes] = []

        if not self._synced:
            self._try_sync()
            if not self._synced:
                return frames

        # Produce complete frames
        while len(self._buffer) >= self._frame_size:
            frame = bytes(self._buffer[:self._frame_size])
            self._buffer = self._buffer[self._frame_size:]
            frames.append(frame)

        return frames

    def _try_sync(self) -> None:
        """Search the buffer for a header byte at the correct interval."""
        hs = self._frame_size

        # Need at least 2 frames worth of data to confirm sync
        min_len = hs * 2
        if len(self._buffer) < min_len:
            return

        # Scan for a valid header byte followed by another 208 bytes later
        for offset in range(len(self._buffer) - hs):
            candidate = self._buffer[offset]
            next_candidate = self._buffer[offset + hs]

            if candidate in self._VALID_HEADERS and next_candidate in self._VALID_HEADERS:
                # Found sync point – discard bytes before the first frame
                if offset > 0:
                    self._buffer = self._buffer[offset:]
                self._synced = True
                return

        # No sync found – keep at most (2 * hs - 1) bytes to avoid
        # unbounded growth, discarding the oldest byte each time
        if len(self._buffer) > min_len * 2:
            self._buffer = self._buffer[-(min_len):]
