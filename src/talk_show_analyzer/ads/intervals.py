"""Ad-interval merging, content complements, and concat-timeline mapping.

The hysteresis state machine labels each 2 s frame. Overlapping ad frames
collapse into ``[start, end)`` intervals on the original recording clock.
Content spans are the complement: that is what transcription keeps.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class AdInterval:
    """A detected advertisement on the original recording timeline, in seconds."""

    start: float
    end: float

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError(f"ad interval ends before it starts: {self.start} > {self.end}")

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class ContentPiece:
    """One kept span, both on the concatenated content clock and the original clock."""

    concat_start: float
    origin_start: float
    length: float

    @property
    def concat_end(self) -> float:
        return self.concat_start + self.length

    @property
    def origin_end(self) -> float:
        return self.origin_start + self.length


def merge_intervals(spans: Iterable[tuple[float, float]], gap: float = 0.0) -> list[AdInterval]:
    """Sort and merge spans that touch or sit within ``gap`` seconds of each other."""
    ordered = sorted((float(s), float(e)) for s, e in spans if e > s)
    if not ordered:
        return []
    cur_s, cur_e = ordered[0]
    merged: list[AdInterval] = []
    for start, end in ordered[1:]:
        if start <= cur_e + gap:
            cur_e = max(cur_e, end)
        else:
            merged.append(AdInterval(cur_s, cur_e))
            cur_s, cur_e = start, end
    merged.append(AdInterval(cur_s, cur_e))
    return merged


def states_to_intervals(
    frame_starts: Sequence[float],
    states: Sequence[str],
    *,
    window: float,
    duration: float | None = None,
) -> list[AdInterval]:
    """Turn per-frame ``ad`` / ``content`` labels into merged intervals.

    Frame ``i`` starts at ``frame_starts[i]`` and was scored on
    ``[start, start + window)``. An ``ad`` decision covers that whole window.
    Consecutive windows overlap by ``window - hop`` and merge into one break.
    The result is clipped to ``duration`` when the decoded audio ends inside
    the last window.
    """
    spans: list[tuple[float, float]] = []
    for start, state in zip(frame_starts, states):
        if state != "ad":
            continue
        end = float(start) + window
        if duration is not None:
            end = min(end, float(duration))
        if end > float(start):
            spans.append((float(start), end))
    return merge_intervals(spans)


def content_spans(
    duration: float,
    ads: Sequence[AdInterval],
    *,
    min_span: float = 0.3,
) -> list[tuple[float, float]]:
    """Return ``[start, end)`` regions of ``[0, duration)`` that are not ads.

    Spans shorter than ``min_span`` are dropped so a sub-frame numerical
    sliver is not sent to the transcriber. The default is well under the
    hysteresis enter/exit times, so a real return from a break is kept.
    """
    if duration <= 0:
        return []
    cursor = 0.0
    spans: list[tuple[float, float]] = []
    for ad in sorted(ads, key=lambda iv: (iv.start, iv.end)):
        start = min(max(0.0, ad.start), duration)
        end = min(max(0.0, ad.end), duration)
        if start > cursor and start - cursor >= min_span:
            spans.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor >= min_span:
        spans.append((cursor, duration))
    return spans


def overlap_seconds(start: float, end: float, intervals: Sequence[AdInterval]) -> float:
    """Seconds of ``[start, end)`` that fall inside any ad interval."""
    if end <= start:
        return 0.0
    total = 0.0
    for iv in intervals:
        lo = max(start, iv.start)
        hi = min(end, iv.end)
        if hi > lo:
            total += hi - lo
    return min(total, end - start)


def overlap_fraction(start: float, end: float, intervals: Sequence[AdInterval]) -> float:
    """Fraction of a segment that overlaps ads. Zero-length segments score 0."""
    dur = end - start
    if dur <= 0:
        return 0.0
    return overlap_seconds(start, end, intervals) / dur


def segment_is_ad(
    start: float,
    end: float,
    intervals: Sequence[AdInterval],
    *,
    drop_overlap: float = 0.5,
) -> bool:
    """True when at least ``drop_overlap`` of the segment lies inside an ad.

    The default keeps a segment whose majority is show content, including
    one that only brushes an ad boundary. That matches the detector's bias
    against cutting real speech.
    """
    return overlap_fraction(start, end, intervals) >= drop_overlap


def build_time_map(spans: Sequence[tuple[float, float]]) -> list[ContentPiece]:
    """Map concatenated content audio back onto the original recording."""
    pieces: list[ContentPiece] = []
    cursor = 0.0
    for start, end in spans:
        length = float(end) - float(start)
        if length <= 0:
            continue
        pieces.append(ContentPiece(concat_start=cursor, origin_start=float(start), length=length))
        cursor += length
    return pieces


def map_segment_times(
    start: float, end: float, pieces: Sequence[ContentPiece]
) -> tuple[float, float] | None:
    """Map a segment on the concatenated clock onto one original content span.

    A whisper segment that straddles a splice (two content spans joined where
    an ad was removed) is clipped to the piece that contains its midpoint.
    The mapped times therefore never cover the removed ad.
    """
    if end <= start or not pieces:
        return None
    mid = (start + end) / 2.0
    piece: ContentPiece | None = None
    for candidate in pieces:
        if candidate.concat_start <= mid < candidate.concat_end:
            piece = candidate
            break
    if piece is None:
        last = pieces[-1]
        if mid >= last.concat_end and mid - last.concat_end <= 1e-3:
            piece = last
        else:
            return None
    clipped_start = max(start, piece.concat_start)
    clipped_end = min(end, piece.concat_end)
    if clipped_end <= clipped_start:
        return None
    origin_start = piece.origin_start + (clipped_start - piece.concat_start)
    origin_end = piece.origin_start + (clipped_end - piece.concat_start)
    return origin_start, origin_end
