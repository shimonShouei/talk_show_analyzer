"""File-level ad detection: decode, score, optional fingerprint, hysteresis."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from loguru import logger

from talk_show_analyzer.ads.audio import SR, WIN, ensure_16k, iter_frame_batches, load16k
from talk_show_analyzer.ads.detector import (
    DEPLOYED_HYSTERESIS,
    HysteresisConfig,
    Model,
    apply_settings_overrides,
    hysteresis_config_from_mapping,
    scores_to_intervals,
)
from talk_show_analyzer.ads.errors import AdDetectionUnavailable
from talk_show_analyzer.ads.intervals import AdInterval

_UNSET = object()
Scorer = Callable[[np.ndarray], np.ndarray]


def _resolve_config(bundle_cfg: dict | None, config: HysteresisConfig | None) -> HysteresisConfig:
    if config is not None:
        return config
    resolved = hysteresis_config_from_mapping(bundle_cfg, DEPLOYED_HYSTERESIS)
    return apply_settings_overrides(resolved)


def _load_optional_library(path: str | Path | None):
    if path is None or str(path).strip() == "":
        logger.info("No ad fingerprint library configured; using the classifier only")
        return None
    library_path = Path(path)
    if not library_path.is_file():
        logger.warning(f"Fingerprint library not found at {library_path}; continuing without it")
        return None
    try:
        from talk_show_analyzer.ads.fingerprint import Library

        library = Library.load(library_path)
    except (
        OSError,
        pickle.UnpicklingError,
        AttributeError,
        ModuleNotFoundError,
        ImportError,
        ValueError,
        TypeError,
        EOFError,
    ) as exc:
        logger.warning(f"Could not load fingerprint library ({exc}); continuing without it")
        return None
    n_spots = len(getattr(library, "meta", []) or [])
    logger.info(f"Loaded fingerprint library with {n_spots} spot(s) from {library_path}")
    return library


def _score_audio(
    samples: np.ndarray, scorer: Scorer, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    starts: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    for batch_starts, frames in iter_frame_batches(samples, batch_size):
        batch_probs = np.asarray(scorer(frames), np.float64).reshape(-1)
        if len(batch_probs) != len(frames):
            raise AdDetectionUnavailable(
                f"ad scorer returned {len(batch_probs)} scores for {len(frames)} frames"
            )
        starts.append(batch_starts)
        probs.append(batch_probs)
    if not starts:
        return np.zeros(0, np.float64), np.zeros(0, np.float64)
    return np.concatenate(starts), np.concatenate(probs)


def _fingerprint_matches(
    samples: np.ndarray,
    frame_starts: np.ndarray,
    library,
    config: HysteresisConfig,
) -> np.ndarray:
    """Match a rolling buffer ending at each frame against the known-ad library."""
    matches = np.zeros(len(frame_starts), dtype=bool)
    if library is None or len(frame_starts) == 0:
        return matches
    buf_n = int(config.fp_buffer_s * SR)
    win_n = int(WIN * SR)
    for i, start in enumerate(frame_starts):
        end = round(float(start) * SR) + win_n
        buf_start = max(0, end - buf_n)
        hit, _votes, _meta = library.active(
            samples[buf_start:end],
            min_votes=config.fp_min_votes,
            max_tail_s=config.fp_max_tail_s,
        )
        matches[i] = bool(hit)
    return matches


def detect_ads_in_file(
    audio_path: str | Path | None = None,
    *,
    classifier_path: str | Path | None | object = _UNSET,
    fingerprint_path: str | Path | None | object = _UNSET,
    panns_checkpoint: str | Path | None | object = _UNSET,
    config: HysteresisConfig | None = None,
    scorer: Scorer | None = None,
    samples: np.ndarray | None = None,
    sample_rate: int = SR,
    batch_size: int | None = None,
) -> list[AdInterval]:
    """Detect advertisement intervals in one recording.

    Pass ``scorer`` (and ``samples``) to run the hysteresis on synthetic frame
    scores without loading weights. Otherwise the classifier pickle is loaded
    from ``classifier_path`` or ``AD_CLASSIFIER_PATH``.

    The fingerprint library is optional. A missing file logs a warning and the
    classifier still runs. A missing classifier raises
    :class:`AdDetectionUnavailable`.

    Returns ``[start, end)`` intervals in seconds on the original timeline.
    """
    from talk_show_analyzer.config import settings

    # Resolve weights before decoding so a missing pickle fails fast.
    bundle_cfg: dict | None = None
    model: Model | None = None
    if scorer is None:
        if classifier_path is _UNSET:
            classifier_path = settings.ad_classifier_path
        if panns_checkpoint is _UNSET:
            panns_checkpoint = settings.ad_panns_checkpoint
        model = Model(
            classifier_path=classifier_path or "",
            panns_checkpoint=panns_checkpoint or None,
            threads=settings.ad_panns_threads,
            device=settings.ad_panns_device,
            batch_size=batch_size or settings.ad_panns_batch_size,
        )
        bundle_cfg = model.cfg
        scorer = model.predict_frames
        used_batch = model.batch_size
        logger.info(f"Ad classifier kind={model.kind} cfg={model.cfg or 'deployed defaults'}")
    else:
        used_batch = batch_size or 32

    if samples is None:
        if audio_path is None:
            raise AdDetectionUnavailable("detect_ads_in_file needs an audio path or samples")
        samples = load16k(audio_path)
        sample_rate = SR
    audio = ensure_16k(samples, sample_rate)
    duration = len(audio) / SR if len(audio) else 0.0

    resolved = _resolve_config(bundle_cfg, config)
    if resolved.thr_off > resolved.thr_on:
        logger.warning(
            f"ad thr_off ({resolved.thr_off}) is above thr_on ({resolved.thr_on}); "
            "the hysteresis band is inverted"
        )

    if fingerprint_path is _UNSET:
        # Synthetic scorers are a test/API path and must not silently open
        # whatever library the ambient environment points at.
        fingerprint_path = "" if model is None else settings.ad_fingerprint_path
    library = _load_optional_library(
        fingerprint_path if isinstance(fingerprint_path, (str, Path)) else None
    )

    frame_starts, probabilities = _score_audio(audio, scorer, used_batch)
    if len(probabilities) == 0:
        logger.info(f"Audio {duration:.1f}s is shorter than the {WIN:.0f}s ad frame; no intervals")
        return []

    fp_matches: Sequence[bool] | None = None
    if library is not None:
        fp_matches = _fingerprint_matches(audio, frame_starts, library, resolved)
        logger.info(f"Fingerprint matched {int(np.sum(fp_matches))} / {len(fp_matches)} frame(s)")

    intervals = scores_to_intervals(
        frame_starts,
        probabilities,
        config=resolved,
        fp_matches=fp_matches,
        duration=duration,
    )
    ad_seconds = sum(iv.duration for iv in intervals)
    logger.info(f"Ad detection: {len(intervals)} interval(s), {ad_seconds:.1f}s / {duration:.1f}s")
    return intervals
