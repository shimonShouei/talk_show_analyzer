"""Transcribe a recording while leaving detected ad spans out of the audio.

``exclude`` mode builds one content-only WAV (ad spans removed with a
sample-accurate trim) and transcribes that file once, so diarization still
sees a single speaker space. Segment times are mapped back onto the original
recording. A segment that crosses a splice is clipped to the content piece
that holds its midpoint, so it cannot stretch across the removed ad.

If rendering the content audio fails, the caller falls back to a full
transcription plus segment filtering. A transcription error itself is not
caught here.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from talk_show_analyzer.ads.intervals import (
    AdInterval,
    ContentPiece,
    build_time_map,
    content_spans,
    map_segment_times,
)
from talk_show_analyzer.ads.transcript import filter_transcript, write_transcript_json

# Shorter than the 2 s analysis frame. Drops numerical slivers only.
MIN_CONTENT_SPAN_S = 0.3


def probe_duration(path: str | Path) -> float:
    """Container duration in seconds, via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    text = (result.stdout or "").strip()
    if result.returncode != 0 or not text:
        err = (result.stderr or "")[-300:]
        raise RuntimeError(f"ffprobe failed for {path}: {err}")
    return float(text)


def render_content_audio(
    src: str | Path,
    dst: str | Path,
    spans: Sequence[tuple[float, float]],
) -> list[ContentPiece]:
    """Write a 16 kHz mono WAV containing ``spans`` of ``src`` concatenated in order."""
    pieces = build_time_map(spans)
    if not pieces:
        raise RuntimeError("no content spans to render")
    filters: list[str] = []
    labels: list[str] = []
    for i, (start, end) in enumerate(spans):
        filters.append(f"[0:a]atrim=start={start:.6f}:end={end:.6f},asetpts=PTS-STARTPTS[a{i}]")
        labels.append(f"[a{i}]")
    graph = ";".join(filters) + ";" + "".join(labels) + f"concat=n={len(spans)}:v=0:a=1[out]"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(src),
        "-filter_complex",
        graph,
        "-map",
        "[out]",
        "-ac",
        "1",
        "-ar",
        "16000",
        str(dst),
    ]
    result = subprocess.run(cmd, check=False, capture_output=True)
    if result.returncode != 0:
        err = (result.stderr or b"").decode("utf-8", errors="replace")[-500:]
        raise ContentRenderError(f"ffmpeg content render failed: {err}")
    return pieces


class ContentRenderError(RuntimeError):
    """The content-only WAV could not be built. Transcription itself did not fail."""


def _map_transcript(result, pieces: Sequence[ContentPiece], duration: float, language: str):
    from talk_show_analyzer.transcription.transcriber import SpeakerSegment, TranscriptionResult

    mapped: list[SpeakerSegment] = []
    for seg in result.segments:
        times = map_segment_times(seg.start, seg.end, pieces)
        if times is None:
            continue
        mapped.append(
            SpeakerSegment(start=times[0], end=times[1], speaker=seg.speaker, text=seg.text)
        )
    raw_text = " ".join(seg.text.strip() for seg in mapped if seg.text and seg.text.strip())
    embeddings = dict(getattr(result, "speaker_embeddings", {}) or {})
    return TranscriptionResult(
        raw_text=raw_text,
        language=language or result.language,
        duration=duration,
        word_count=len(raw_text.split()) if raw_text else 0,
        segments=mapped,
        speaker_embeddings=embeddings,
    )


def transcribe_excluding_ads(
    transcriber,
    audio_path: str | Path,
    ad_intervals: Sequence[AdInterval],
    *,
    language: str = "he",
    output_json: str | Path | None = None,
    drop_overlap: float = 0.5,
    duration: float | None = None,
):
    """Transcribe ``audio_path``, leaving ``ad_intervals`` out of the audio.

    With no intervals this delegates to ``transcriber.transcribe_file``. When
    the content render fails, the full file is transcribed and segments that
    are mostly inside an ad are dropped instead.
    """
    audio_path = Path(audio_path)
    intervals = list(ad_intervals)
    if not intervals:
        return transcriber.transcribe_file(audio_path, output_json=output_json, language=language)

    if duration is None:
        duration = probe_duration(audio_path)
    spans = content_spans(duration, intervals, min_span=MIN_CONTENT_SPAN_S)
    covers_everything = (
        len(spans) == 1 and spans[0][0] <= 1e-3 and abs(spans[0][1] - duration) <= 1e-2
    )
    if covers_everything:
        return transcriber.transcribe_file(audio_path, output_json=output_json, language=language)

    if not spans:
        logger.warning("Ad detection covered the entire recording; transcription will be empty")
        from talk_show_analyzer.transcription.transcriber import TranscriptionResult

        empty = TranscriptionResult(
            raw_text="",
            language=language,
            duration=duration,
            word_count=0,
            segments=[],
        )
        if output_json:
            write_transcript_json(output_json, empty, intervals)
        return empty

    tmp = tempfile.mkdtemp(prefix="adskip_")
    content_path = Path(tmp) / "content.wav"
    try:
        pieces = render_content_audio(audio_path, content_path, spans)
    except ContentRenderError as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        logger.warning(
            f"Could not cut ad intervals out of the audio ({exc}); "
            "transcribing the full file and dropping ad segments"
        )
        full = transcriber.transcribe_file(audio_path, language=language)
        mapped = filter_transcript(full, intervals, drop_overlap=drop_overlap)
        if output_json:
            write_transcript_json(output_json, mapped, intervals)
            logger.info(f"Saved transcript to: {output_json}")
        return mapped

    kept = sum(piece.length for piece in pieces)
    logger.info(
        f"Transcribing {kept:.1f}s of content "
        f"({duration - kept:.1f}s of ads removed, {len(spans)} span(s))"
    )
    try:
        content_result = transcriber.transcribe_file(content_path, language=language)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    mapped = _map_transcript(content_result, pieces, duration, language)

    if output_json:
        write_transcript_json(output_json, mapped, intervals)
        logger.info(f"Saved transcript to: {output_json}")
    return mapped
