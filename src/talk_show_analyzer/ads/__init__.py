"""Opt-in audio advertisement detection.

Disabled unless ``AD_DETECTION_ENABLED`` is set. See ``detect_ads_in_file``.
"""

from talk_show_analyzer.ads.detector import (
    DEPLOYED_HYSTERESIS,
    Hysteresis,
    HysteresisConfig,
    scores_to_intervals,
)
from talk_show_analyzer.ads.errors import AdDetectionUnavailable
from talk_show_analyzer.ads.intervals import AdInterval, content_spans, merge_intervals
from talk_show_analyzer.ads.service import detect_ads_in_file

__all__ = [
    "DEPLOYED_HYSTERESIS",
    "AdDetectionUnavailable",
    "AdInterval",
    "Hysteresis",
    "HysteresisConfig",
    "content_spans",
    "detect_ads_in_file",
    "merge_intervals",
    "scores_to_intervals",
]
