"""Pipeline integration for optional ad detection.

Uses an in-memory SQLite database and fake transcriber / scorer results so
the tests do not load PANNs, Whisper, or the classifier pickle.
"""

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pytest

from talk_show_analyzer.ads.errors import AdDetectionUnavailable
from talk_show_analyzer.ads.intervals import AdInterval
from talk_show_analyzer.models import AdIntervalORM, Base, Episode, Station
from talk_show_analyzer.pipeline import orchestrator as orch_mod
from talk_show_analyzer.transcription.transcriber import SpeakerSegment, TranscriptionResult


@pytest.fixture
def session():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    db = sessionmaker(bind=engine)()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def patched_session(session, monkeypatch):
    @contextmanager
    def fake_session():
        yield session

    monkeypatch.setattr(orch_mod, "get_session", fake_session)
    return session


def _episode(session) -> int:
    station = Station(name="103fm", stream_url="http://example/stream")
    session.add(station)
    session.commit()
    episode = Episode(
        station_id=station.id,
        recorded_at=datetime(2024, 1, 1, 7, 30),
        duration=3600.0,
        audio_path="/tmp/show.mp3",
        language="he",
        word_count=0,
        raw_text="",
        status="pending",
    )
    session.add(episode)
    session.commit()
    return episode.id


def _orchestrator():
    return orch_mod.PipelineOrchestrator.__new__(orch_mod.PipelineOrchestrator)


def _transcript() -> TranscriptionResult:
    return TranscriptionResult(
        raw_text="hello buy now back to the show",
        language="he",
        duration=30.0,
        word_count=7,
        segments=[
            SpeakerSegment(0.0, 5.0, "HOST", "hello"),
            SpeakerSegment(10.0, 20.0, "AD", "buy now"),
            SpeakerSegment(22.0, 30.0, "HOST", "back to the show"),
        ],
    )


def test_detect_ads_disabled_skips_the_model(patched_session, monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("detector should not run when disabled")

    monkeypatch.setattr(orch_mod, "detect_ads_in_file", boom)
    monkeypatch.setattr(orch_mod.settings, "ad_detection_enabled", False)
    orch = _orchestrator()
    episode_id = _episode(patched_session)

    assert orch._step_detect_ads(episode_id, Path("/tmp/show.mp3")) == []
    assert patched_session.query(AdIntervalORM).count() == 0


def test_missing_weights_do_not_fail_the_step(patched_session, monkeypatch):
    monkeypatch.setattr(orch_mod.settings, "ad_detection_enabled", True)

    def missing(_path):
        raise AdDetectionUnavailable("ad_clf.pkl not found")

    monkeypatch.setattr(orch_mod, "detect_ads_in_file", missing)
    orch = _orchestrator()
    episode_id = _episode(patched_session)

    assert orch._step_detect_ads(episode_id, Path("/tmp/show.mp3")) == []
    assert patched_session.query(AdIntervalORM).count() == 0


def test_detected_intervals_are_persisted_and_replaced(patched_session, monkeypatch):
    monkeypatch.setattr(orch_mod.settings, "ad_detection_enabled", True)
    stored = {"intervals": [AdInterval(1.0, 4.0), AdInterval(10.0, 12.5)]}

    def fake_detect(_path):
        return list(stored["intervals"])

    monkeypatch.setattr(orch_mod, "detect_ads_in_file", fake_detect)
    orch = _orchestrator()
    episode_id = _episode(patched_session)
    audio = Path("/tmp/show.mp3")

    first = orch._step_detect_ads(episode_id, audio)
    assert [(iv.start, iv.end) for iv in first] == [(1.0, 4.0), (10.0, 12.5)]

    stored["intervals"] = [AdInterval(40.0, 55.0)]
    second = orch._step_detect_ads(episode_id, audio)
    rows = (
        patched_session.query(AdIntervalORM)
        .filter_by(episode_id=episode_id)
        .order_by(AdIntervalORM.start_seconds)
        .all()
    )
    assert [(row.start_seconds, row.end_seconds) for row in rows] == [(40.0, 55.0)]
    assert [(iv.start, iv.end) for iv in second] == [(40.0, 55.0)]
    assert orch._load_ad_intervals(episode_id) == [AdInterval(40.0, 55.0)]


def test_transcribe_without_ads_uses_the_whole_file(monkeypatch, tmp_path):
    audio = tmp_path / "show.mp3"
    audio.write_bytes(b"")
    seen = {}

    class _Transcriber:
        def transcribe_file(self, path, output_json=None, language="he"):
            seen["path"] = Path(path)
            seen["output_json"] = output_json
            seen["language"] = language
            return _transcript()

    monkeypatch.setattr(orch_mod.settings, "ad_detection_mode", "exclude")
    orch = _orchestrator()
    orch.transcriber = _Transcriber()
    result = orch._step_transcribe(audio, [])
    assert seen["path"] == audio
    assert seen["language"] == "he"
    assert len(result.segments) == 3


def test_mark_mode_drops_segments_that_are_mostly_ads(monkeypatch, tmp_path):
    audio = tmp_path / "show.mp3"
    audio.write_bytes(b"")

    class _Transcriber:
        def transcribe_file(self, path, output_json=None, language="he"):
            return _transcript()

    monkeypatch.setattr(orch_mod.settings, "ad_detection_mode", "mark")
    monkeypatch.setattr(orch_mod.settings, "ad_segment_drop_overlap", 0.5)
    orch = _orchestrator()
    orch.transcriber = _Transcriber()
    result = orch._step_transcribe(audio, [AdInterval(10.0, 20.0)])

    assert [seg.text for seg in result.segments] == ["hello", "back to the show"]
    assert "buy now" not in result.raw_text
    saved = audio.parent / "show_transcript.json"
    assert saved.exists()
    text = saved.read_text(encoding="utf-8")
    assert "buy now" not in text
    assert "ad_intervals" in text


def test_exclude_mode_does_not_transcribe_the_ad_audio(monkeypatch, tmp_path):
    audio = tmp_path / "show.mp3"
    audio.write_bytes(b"")
    seen = {}

    class _Transcriber:
        def transcribe_file(self, *_args, **_kwargs):
            raise AssertionError("full-file transcription should not be used in exclude mode")

    def fake_exclude(transcriber, audio_path, intervals, **kwargs):
        seen["intervals"] = list(intervals)
        seen["language"] = kwargs.get("language")
        seen["output_json"] = kwargs.get("output_json")
        return _transcript()

    monkeypatch.setattr(orch_mod.settings, "ad_detection_mode", "exclude")
    monkeypatch.setattr(orch_mod, "transcribe_excluding_ads", fake_exclude)
    orch = _orchestrator()
    orch.transcriber = _Transcriber()
    orch._step_transcribe(audio, [AdInterval(5.0, 15.0)])
    assert seen["intervals"] == [AdInterval(5.0, 15.0)]
    assert seen["language"] == "he"
    assert Path(seen["output_json"]).name == "show_transcript.json"


def test_run_from_file_detects_ads_before_transcription(patched_session, monkeypatch, tmp_path):
    audio = tmp_path / "show.mp3"
    audio.write_bytes(b"audio")
    order = []

    orch = _orchestrator()

    def detect(episode_id, audio_path):
        order.append("detect_ads")
        assert Path(audio_path) == audio
        return [AdInterval(5.0, 15.0)]

    def transcribe(audio_path, ad_intervals=None):
        order.append("transcribe")
        assert [iv.start for iv in ad_intervals] == [5.0]
        return TranscriptionResult(
            raw_text="hello",
            language="he",
            duration=30.0,
            word_count=1,
            segments=[SpeakerSegment(0.0, 5.0, "HOST", "hello")],
        )

    def chunk(_transcript, _episode_id):
        order.append("chunk_analyze")
        return {}, [], []

    def deferred(_transcript, speakers, _episode_id):
        order.append("deferred_resolve")
        return speakers

    def hosts(*_args, **_kwargs):
        order.append("resolve_hosts")

    def enrich(*_args, **_kwargs):
        order.append("enrich_parts")
        return {}

    def store(*_args, **_kwargs):
        order.append("store")
        return {}

    orch._step_detect_ads = detect
    orch._step_transcribe = transcribe
    orch._step_chunk_analyze = chunk
    orch._step_deferred_resolve = deferred
    orch._step_resolve_hosts = hosts
    orch._step_enrich_parts = enrich
    orch._step_store = store

    episode = orch.run_from_file(audio, station="103fm")
    assert order[:2] == ["detect_ads", "transcribe"]
    assert order == [
        "detect_ads",
        "transcribe",
        "chunk_analyze",
        "deferred_resolve",
        "resolve_hosts",
        "enrich_parts",
        "store",
    ]
    assert episode is not None
    assert episode.audio_path == str(audio)
