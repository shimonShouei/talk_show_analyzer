"""Drop transcript segments that fall inside detected ad intervals."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from talk_show_analyzer.ads.intervals import AdInterval, segment_is_ad


def filter_transcript(result, intervals: Sequence[AdInterval], *, drop_overlap: float = 0.5):
    """Return a copy of ``result`` without segments that are mostly ads.

    A segment is removed only when at least ``drop_overlap`` of its duration
    (default half) lies inside an ad interval. Boundary segments that are
    mostly show content stay. ``duration`` is the original recording length
    so later timestamps keep their meaning; ``raw_text`` and ``word_count``
    are rebuilt from the kept segments.
    """
    from talk_show_analyzer.transcription.transcriber import TranscriptionResult

    kept = [
        seg
        for seg in result.segments
        if not segment_is_ad(seg.start, seg.end, intervals, drop_overlap=drop_overlap)
    ]
    raw_text = " ".join(seg.text.strip() for seg in kept if seg.text and seg.text.strip())
    return TranscriptionResult(
        raw_text=raw_text,
        language=result.language,
        duration=result.duration,
        word_count=len(raw_text.split()) if raw_text else 0,
        segments=kept,
        speaker_embeddings=dict(getattr(result, "speaker_embeddings", {}) or {}),
    )


def write_transcript_json(
    path: str | Path,
    result,
    ad_intervals: Sequence[AdInterval] | None = None,
) -> None:
    """Write the transcript JSON the pipeline resumes from.

    When intervals were detected they are stored alongside the transcript so
    a resumed run can see what was filtered. The loader ignores unknown keys.
    """
    payload = result.to_dict()
    if ad_intervals:
        payload["ad_intervals"] = [{"start": iv.start, "end": iv.end} for iv in ad_intervals]
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
