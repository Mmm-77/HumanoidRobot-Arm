"""Tests for frame_parser: header-based sync + fixed-size frame extraction."""

from humanoid_arm_communication.frame_parser import FrameParser
from humanoid_arm_communication.protocol import HEADER_UPLOAD_UPPER, UPLOAD_FRAME_SIZE


def _frame(header: int = HEADER_UPLOAD_UPPER) -> bytes:
    """Build a dummy upload frame of UPLOAD_FRAME_SIZE bytes with a valid header."""
    data = bytearray(UPLOAD_FRAME_SIZE)
    data[0] = header
    return bytes(data)


# --- Basic buffer / reset (unchanged) ---

def test_empty_feed():
    parser = FrameParser()
    frames = parser.feed(b"")
    assert frames == []


def test_partial_frame():
    parser = FrameParser()
    partial = b"\x00" * 50
    result = parser.feed(partial)
    assert result == []
    assert parser.buffered_bytes == 50


def test_reset():
    parser = FrameParser()
    _ = parser.feed(b"\x00" * 50)
    parser.reset()
    assert parser.buffered_bytes == 0


# --- Sync-aware tests (require 2+ frames with valid headers) ---

def test_exact_one_frame():
    """A single frame is not enough to sync — parser holds it in buffer."""
    parser = FrameParser()
    frame = _frame()
    result = parser.feed(frame)
    assert result == []
    assert parser.buffered_bytes == UPLOAD_FRAME_SIZE


def test_sync_with_two_frames():
    """Two consecutive frames with valid headers → sync and emit both."""
    parser = FrameParser()
    f1 = _frame(HEADER_UPLOAD_UPPER)
    f2 = _frame(HEADER_UPLOAD_UPPER)
    result = parser.feed(f1 + f2)
    assert parser.is_synced
    assert len(result) == 2
    assert result[0] == f1
    assert result[1] == f2


def test_accumulate_to_sync():
    """Partial data followed by enough data to reach 2 frames → sync + emit."""
    parser = FrameParser()
    f1 = _frame(HEADER_UPLOAD_UPPER)
    f2 = _frame(HEADER_UPLOAD_UPPER)
    # Feed first frame
    _ = parser.feed(f1)
    # Feed second frame — now the parser has 2x frames and can sync
    result = parser.feed(f2)
    assert parser.is_synced
    assert len(result) == 2
    assert parser.buffered_bytes == 0


def test_multiple_frames():
    """Three frames with correct headers → all emitted."""
    parser = FrameParser()
    f1 = _frame(HEADER_UPLOAD_UPPER)
    f2 = _frame(HEADER_UPLOAD_UPPER)
    f3 = _frame(HEADER_UPLOAD_UPPER)
    result = parser.feed(f1 + f2 + f3)
    assert parser.is_synced
    assert len(result) == 3


def test_sync_with_misaligned_prefix():
    """Random bytes before the first valid header are discarded on sync."""
    parser = FrameParser()
    prefix = b"\x00" * 10
    f1 = _frame(HEADER_UPLOAD_UPPER)
    f2 = _frame(HEADER_UPLOAD_UPPER)
    result = parser.feed(prefix + f1 + f2)
    assert parser.is_synced
    assert len(result) == 2
    assert result[0] == f1
    assert result[1] == f2


def test_no_sync_without_valid_headers():
    """Non-header bytes at frame-size intervals should not trigger sync."""
    parser = FrameParser()
    # 0x00 is not a valid header
    junk = bytes([0x00]) + b"\x00" * (UPLOAD_FRAME_SIZE - 1)
    result = parser.feed(junk + junk + junk)
    assert not parser.is_synced
    assert result == []


def test_sync_with_lower_header():
    """0x41 header (lower body) should also trigger sync."""
    parser = FrameParser()
    f1 = _frame(0x41)
    f2 = _frame(0x41)
    result = parser.feed(f1 + f2)
    assert parser.is_synced
    assert len(result) == 2


def test_mixed_upper_lower_headers():
    """Mixed 0x31 / 0x41 headers at correct interval → sync."""
    parser = FrameParser()
    f1 = _frame(HEADER_UPLOAD_UPPER)   # 0x31
    f2 = _frame(0x41)                   # 0x41
    result = parser.feed(f1 + f2)
    assert parser.is_synced
    assert len(result) == 2
