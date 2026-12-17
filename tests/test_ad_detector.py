"""Unit tests for ad-interval detection.

These cover the hysteresis state machine, interval merging, content-span
complements, concat-timeline mapping, and the file-level scorer hook.
No PANNs checkpoint or classifier pickle is required.
"""

import io
import pickle
import wave
from pathlib import Path

import numpy as np
import pytest

from talk_show_analyzer.ads import (
    DEPLOYED_HYSTERESIS,
    Hysteresis,
    HysteresisConfig,
    content_spans,
    detect_ads_in_file,
    scores_to_intervals,
)
from talk_show_analyzer.ads.detector import (
    Model,
    hysteresis_config_from_mapping,
    run_hysteresis,
)
from talk_show_analyzer.ads.errors import AdDetectionUnavailable
from talk_show_analyzer.ads.exclude import probe_duration, render_content_audio
from talk_show_analyzer.ads.intervals import (
    AdInterval,
    build_time_map,
    map_segment_times,
    merge_intervals,
    overlap_fraction,
    segment_is_ad,
    states_to_intervals,
)

# Isolated from the deployed smoother so each assertion is one rule.
_TIGHT = HysteresisConfig(
    thr_on=0.97,
    thr_off=0.728,
    smooth=1,
    enter_s=2,
    exit_s=4,
    fp_hold=3,
)


def _states(probabilities, config=_TIGHT, fp_matches=None):
    return [state for state, _ps in run_hysteresis(probabilities, config, fp_matches)]


def test_deployed_thresholds_match_adskipper_operating_point():
    cfg = DEPLOYED_HYSTERESIS
    assert cfg.thr_on == pytest.approx(0.97)
    assert cfg.thr_off == pytest.approx(0.728)
    assert cfg.smooth == 7
    assert cfg.enter_s == 2
    assert cfg.exit_s == 4
    assert cfg.fp_hold == 4
    assert cfg.fp_min_votes == 15
    assert cfg.fp_max_tail_s == pytest.approx(1.5)
    assert cfg.fp_buffer_s == pytest.approx(6.0)


def test_pickle_cfg_aliases_overlay_defaults():
    cfg = hysteresis_config_from_mapping(
        {"thr_on": 0.9, "enter": 3, "exit": 5, "fp_votes": 11, "smooth": 3}
    )
    assert cfg.thr_on == pytest.approx(0.9)
    assert cfg.enter_s == 3
    assert cfg.exit_s == 5
    assert cfg.fp_min_votes == 11
    assert cfg.smooth == 3
    assert cfg.thr_off == pytest.approx(0.728)


def test_does_not_enter_on_a_single_high_frame():
    assert _states([0.99]) == ["content"]
    assert _states([0.99, 0.0]) == ["content", "content"]


def test_enters_after_two_high_frames_and_exits_after_four_low_frames():
    # Frame 0 arms the counter, frame 1 enters. The frame that completes the
    # exit count is already labeled content, so only the three preceding low
    # frames stay inside the ad.
    assert _states([1, 1, 0, 0, 0, 0]) == [
        "content",
        "ad",
        "ad",
        "ad",
        "ad",
        "content",
    ]


def test_band_between_thresholds_holds_the_current_state():
    # 0.8 is below thr_on (does not enter) and above thr_off (does not leave).
    assert _states([0.8, 0.8, 0.8]) == ["content", "content", "content"]
    held = _states([1, 1, 0.8, 0.8, 0.8, 0.8])
    assert held[1:] == ["ad", "ad", "ad", "ad", "ad"]


def test_smoothing_ignores_a_one_frame_spike():
    # Mean of 7 frames with a single 1.0 is ~0.14, under thr_on 0.97.
    probs = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    states = _states(probs, DEPLOYED_HYSTERESIS)
    assert states == ["content"] * len(probs)


def test_fingerprint_hit_forces_ad_then_holds():
    states = _states(
        [0, 0, 0, 0, 0, 0, 0],
        _TIGHT,
        fp_matches=[True, False, False, False, False, False, False],
    )
    # 3 forced frames (fp_hold includes the matching frame) then 3 more
    # below thr_off, and the 4th low frame releases.
    assert states == ["ad", "ad", "ad", "ad", "ad", "ad", "content"]


def test_hysteresis_step_reports_smoothed_probability():
    machine = Hysteresis(thr_on=0.97, thr_off=0.728, smooth=2, enter_s=2, exit_s=4)
    _state, first = machine.step(1.0)
    _state, second = machine.step(0.0)
    assert first == pytest.approx(1.0)
    assert second == pytest.approx(0.5)


def test_states_to_intervals_merges_overlapping_windows_and_clips():
    intervals = states_to_intervals([0, 1, 2], ["ad", "ad", "content"], window=2.0)
    assert intervals == [AdInterval(0.0, 3.0)]
    clipped = states_to_intervals([9.0], ["ad"], window=2.0, duration=10.0)
    assert clipped == [AdInterval(9.0, 10.0)]


def test_merge_intervals_closes_small_gaps():
    merged = merge_intervals([(0, 5), (5, 8), (10, 12), (12.2, 14)], gap=0.25)
    assert merged == [AdInterval(0.0, 8.0), AdInterval(10.0, 14.0)]


def test_content_spans_are_the_complement_of_ads():
    spans = content_spans(100, [AdInterval(10, 20), AdInterval(50, 60)])
    assert spans == [(0.0, 10.0), (20.0, 50.0), (60.0, 100.0)]
    # Overlapping ads collapse, and a sub-min_span gap is not a content span.
    overlapping = content_spans(30, [AdInterval(0, 10), AdInterval(10.1, 20)], min_span=0.3)
    assert overlapping == [(20.0, 30.0)]


def test_segment_drop_keeps_majority_content():
    ads = [AdInterval(0, 10)]
    assert segment_is_ad(0, 10, ads, drop_overlap=0.5)
    assert segment_is_ad(0, 10, ads, drop_overlap=0.5)  # fully inside
    assert not segment_is_ad(0, 10, [AdInterval(0, 4)], drop_overlap=0.5)
    assert overlap_fraction(8, 12, ads) == pytest.approx(0.5)
    assert segment_is_ad(8, 12, ads, drop_overlap=0.5)
    assert not segment_is_ad(9, 13, ads, drop_overlap=0.5)


def test_map_segment_times_does_not_span_a_removed_ad():
    pieces = build_time_map([(0.0, 10.0), (30.0, 40.0)])
    assert map_segment_times(0.0, 2.0, pieces) == pytest.approx((0.0, 2.0))
    # Midpoint is on the second piece; the tail that crossed the splice is clipped.
    mapped = map_segment_times(9.5, 10.5, pieces)
    assert mapped == pytest.approx((30.0, 30.5))


def test_scores_to_intervals_includes_enter_delay():
    # 11 frames at t=0..10, all certainly ad, smooth=1, enter_s=2.
    # The first frame only arms the counter, so the interval starts at t=1
    # and runs through the end of the last 2s window, clipped to the file.
    starts = [float(i) for i in range(11)]
    intervals = scores_to_intervals(starts, [0.99] * 11, config=_TIGHT, duration=12.0, window=2.0)
    assert len(intervals) == 1
    assert intervals[0].start == pytest.approx(1.0)
    assert intervals[0].end == pytest.approx(12.0)


def test_detect_ads_in_file_uses_scorer_without_weights():
    samples = np.zeros(12 * 16000, np.float32)

    def scorer(frames):
        return np.full(len(frames), 0.99)

    intervals = detect_ads_in_file(
        samples=samples,
        scorer=scorer,
        config=_TIGHT,
        fingerprint_path="",
    )
    assert len(intervals) == 1
    assert intervals[0].start == pytest.approx(1.0)
    assert intervals[0].end == pytest.approx(12.0)


def test_detect_ads_in_file_low_scores_cut_nothing():
    samples = np.zeros(8 * 16000, np.float32)
    intervals = detect_ads_in_file(
        samples=samples,
        scorer=lambda frames: np.zeros(len(frames)),
        config=_TIGHT,
        fingerprint_path="",
    )
    assert intervals == []


def test_short_audio_yields_no_intervals_and_does_not_score():
    def scorer(frames):
        raise AssertionError(f"scorer should not run, got {len(frames)} frames")

    intervals = detect_ads_in_file(
        samples=np.zeros(16000, np.float32),
        scorer=scorer,
        config=_TIGHT,
        fingerprint_path="",
    )
    assert intervals == []


def test_missing_classifier_raises_before_decoding():
    with pytest.raises(AdDetectionUnavailable, match="ad classifier not found"):
        detect_ads_in_file(
            samples=np.zeros(10, np.float32),
            classifier_path="",
            fingerprint_path="",
        )


def test_missing_fingerprint_library_is_optional():
    samples = np.zeros(8 * 16000, np.float32)
    intervals = detect_ads_in_file(
        samples=samples,
        scorer=lambda frames: np.zeros(len(frames)),
        config=_TIGHT,
        fingerprint_path="/no/such/fp_library.pkl",
    )
    assert intervals == []


def test_model_predict_frames_batches_and_pads():
    class _Scaler:
        def transform(self, features):
            return features

    class _Clf:
        def predict_proba(self, features):
            prob = features.mean(axis=1)
            return np.stack([1 - prob, prob], axis=1)

    model = Model.__new__(Model)
    model.bundle = {"scaler": _Scaler(), "clf": _Clf()}
    model.kind = "panns"
    model.batch_size = 2
    model.panns = None
    model.feats = lambda frames: np.full((len(frames), 4), 0.8, np.float32)

    probs = model.predict_frames(np.zeros((5, 8), np.float32))
    assert probs.shape == (5,)
    assert np.allclose(probs, 0.8)
    assert model.predict(np.zeros(100, np.float32)) == pytest.approx(0.8)
    assert model.predict_frames(np.zeros((0, 8), np.float32)).shape == (0,)


def test_settings_overrides_replace_only_provided_fields(monkeypatch):
    from talk_show_analyzer.ads.detector import apply_settings_overrides
    from talk_show_analyzer.config import settings

    for name in (
        "ad_thr_on",
        "ad_thr_off",
        "ad_smooth",
        "ad_enter_seconds",
        "ad_exit_seconds",
        "ad_fp_hold_seconds",
        "ad_fp_min_votes",
        "ad_fp_max_tail_seconds",
        "ad_fp_buffer_seconds",
    ):
        monkeypatch.setattr(settings, name, None)
    monkeypatch.setattr(settings, "ad_thr_on", 0.5)
    monkeypatch.setattr(settings, "ad_enter_seconds", 3)
    cfg = apply_settings_overrides(DEPLOYED_HYSTERESIS)
    assert cfg.thr_on == pytest.approx(0.5)
    assert cfg.enter_s == 3
    assert cfg.thr_off == pytest.approx(0.728)
    assert cfg.smooth == 7


def test_unpickler_accepts_adskipper_library_class():
    from talk_show_analyzer.ads.fingerprint import Library, _CompatUnpickler

    assert _CompatUnpickler(io.BytesIO(b"")).find_class("fingerprint", "Library") is Library
    library = Library()
    blob = pickle.dumps(library)
    loaded = Library.load(io.BytesIO(blob))
    assert len(loaded.meta) == 0


def test_fingerprint_matches_a_spot_it_was_built_from():
    pytest.importorskip("scipy")
    from talk_show_analyzer.ads.fingerprint import Library

    rng = np.random.default_rng(0)
    spot = rng.standard_normal(16000 * 6).astype(np.float32) * 0.2
    library = Library()
    library.add(spot, {"id": "toyota"})
    library.finalize()
    hit, votes, meta = library.active(spot, min_votes=1, max_tail_s=6.0)
    assert hit
    assert votes >= 1
    assert meta["id"] == "toyota"
    silence = np.zeros_like(spot)
    assert library.active(silence, min_votes=1, max_tail_s=6.0)[0] is False


def test_render_content_audio_drops_the_ad_span(tmp_path: Path):
    sr = 16000
    duration_s = 4
    src = tmp_path / "show.wav"
    with wave.open(str(src), "w") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sr)
        handle.writeframes(b"\x00\x00" * (sr * duration_s))

    dst = tmp_path / "content.wav"
    pieces = render_content_audio(src, dst, [(0.0, 1.0), (3.0, 4.0)])
    assert probe_duration(dst) == pytest.approx(2.0, abs=0.05)
    assert pieces[0].origin_start == pytest.approx(0.0)
    assert pieces[1].origin_start == pytest.approx(3.0)
    mapped = map_segment_times(1.2, 1.8, pieces)
    assert mapped == pytest.approx((3.2, 3.8))
