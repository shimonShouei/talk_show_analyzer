"""Runtime ad detector: frame probabilities, causal smoothing, hysteresis.

Label rules baked into the deployed thresholds (they are not re-tuned here):

* Public-service announcements and sponsored news intros count as ads.
* Station IDs and station promos do not.
* Entering "ad" requires a high score (default 0.97) sustained for 2 s, and
  leaving it requires 4 s under 0.728. The asymmetry is deliberate: a false
  "ad" cuts show content, a late enter only leaves a few seconds of ad audio
  in the transcript.

``Hysteresis`` is the AdSkipper state machine, unchanged. One ``step`` is one
frame, and the deployed hop is 1 s, so ``enter_s`` / ``exit_s`` / ``fp_hold``
are seconds.
"""

from __future__ import annotations

import pickle
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from talk_show_analyzer.ads.audio import WIN, light_feats
from talk_show_analyzer.ads.errors import AdDetectionUnavailable
from talk_show_analyzer.ads.intervals import AdInterval, states_to_intervals


@dataclass(frozen=True)
class HysteresisConfig:
    """Deployed AdSkipper decision parameters.

    ``smooth`` is the number of frame probabilities averaged before the
    thresholds. ``enter_s``, ``exit_s``, and ``fp_hold`` are frame counts
    (seconds, at the 1 s hop). ``fp_min_votes`` / ``fp_max_tail_s`` /
    ``fp_buffer_s`` belong to the optional fingerprint override.
    """

    thr_on: float = 0.97
    thr_off: float = 0.728
    smooth: int = 7
    enter_s: float = 2
    exit_s: float = 4
    fp_hold: float = 4
    fp_min_votes: int = 15
    fp_max_tail_s: float = 1.5
    fp_buffer_s: float = 6.0


# Gold-hour operating point from AdSkipper: precision 0.90, 96% ad recall,
# F1 0.93, about 1.5% of content removed (mostly the 4 s exit lag).
DEPLOYED_HYSTERESIS = HysteresisConfig()

# Keys written into ad_clf.pkl's ``cfg`` dict. AdSkipper uses a mix of
# ``enter`` / ``enter_s`` style names; accept both.
_CFG_ALIASES: dict[str, tuple[str, ...]] = {
    "thr_on": ("thr_on",),
    "thr_off": ("thr_off",),
    "smooth": ("smooth",),
    "enter_s": ("enter_s", "enter"),
    "exit_s": ("exit_s", "exit"),
    "fp_hold": ("fp_hold", "fp_hold_s"),
    "fp_min_votes": ("fp_votes", "fp_min_votes", "min_votes"),
    "fp_max_tail_s": ("fp_max_tail_s", "max_tail_s"),
    "fp_buffer_s": ("fp_buffer_s", "buffer_s"),
}


def hysteresis_config_from_mapping(
    cfg: dict | None = None, base: HysteresisConfig = DEPLOYED_HYSTERESIS
) -> HysteresisConfig:
    """Overlay a classifier pickle ``cfg`` dict on the deployed defaults."""
    data = asdict(base)
    for field, keys in _CFG_ALIASES.items():
        if not cfg:
            break
        for key in keys:
            if key in cfg and cfg[key] is not None:
                data[field] = cfg[key]
                break
    data["smooth"] = int(data["smooth"])
    data["fp_min_votes"] = int(data["fp_min_votes"])
    return HysteresisConfig(**data)


def apply_settings_overrides(config: HysteresisConfig) -> HysteresisConfig:
    """Apply explicit ``AD_*`` environment overrides. Unset values stay put."""
    from talk_show_analyzer.config import settings

    overrides = {
        "thr_on": settings.ad_thr_on,
        "thr_off": settings.ad_thr_off,
        "smooth": settings.ad_smooth,
        "enter_s": settings.ad_enter_seconds,
        "exit_s": settings.ad_exit_seconds,
        "fp_hold": settings.ad_fp_hold_seconds,
        "fp_min_votes": settings.ad_fp_min_votes,
        "fp_max_tail_s": settings.ad_fp_max_tail_seconds,
        "fp_buffer_s": settings.ad_fp_buffer_seconds,
    }
    data = asdict(config)
    for field, value in overrides.items():
        if value is not None:
            data[field] = value
    data["smooth"] = int(data["smooth"])
    data["fp_min_votes"] = int(data["fp_min_votes"])
    return HysteresisConfig(**data)


class Hysteresis:
    """Causal smoother plus enter/exit counters, with an optional fingerprint force.

    The mean of the last ``smooth`` frame scores is compared to the thresholds.
    From content, ``enter_s`` consecutive frames at or above ``thr_on`` (or a
    fingerprint hit) enter ad. From ad, ``exit_s`` consecutive frames below
    ``thr_off`` return to content. A fingerprint hit forces ad for ``fp_hold``
    frames, including the frame that matched.

    Scores that land between ``thr_off`` and ``thr_on`` do not move the
    counter, so a break is not released by a brief dip and content is not
    cut by a brief spike.
    """

    def __init__(
        self,
        thr_on: float,
        thr_off: float,
        smooth: int = 7,
        enter_s: float = 2,
        exit_s: float = 4,
        fp_hold: float = 4,
    ):
        self.thr_on = float(thr_on)
        self.thr_off = float(thr_off)
        self.enter_s = enter_s
        self.exit_s = exit_s
        self.fp_hold = fp_hold
        self.buf: deque[float] = deque(maxlen=max(1, int(smooth)))
        self.state = "content"
        self.cnt = 0
        self.fp_left = 0.0

    @classmethod
    def from_config(cls, config: HysteresisConfig) -> Hysteresis:
        return cls(
            thr_on=config.thr_on,
            thr_off=config.thr_off,
            smooth=config.smooth,
            enter_s=config.enter_s,
            exit_s=config.exit_s,
            fp_hold=config.fp_hold,
        )

    def step(self, p: float, fp_match: bool = False) -> tuple[str, float]:
        """Consume one frame probability. Returns ``(state, smoothed_p)``."""
        self.buf.append(float(p))
        smoothed = float(np.mean(self.buf))
        if fp_match:
            self.fp_left = self.fp_hold
        forced = self.fp_left > 0
        self.fp_left = max(0.0, self.fp_left - 1)
        if self.state == "content":
            self.cnt = self.cnt + 1 if (smoothed >= self.thr_on or forced) else 0
            if forced or self.cnt >= self.enter_s:
                self.state, self.cnt = "ad", 0
        else:
            self.cnt = self.cnt + 1 if (smoothed < self.thr_off and not forced) else 0
            if self.cnt >= self.exit_s:
                self.state, self.cnt = "content", 0
        return self.state, smoothed


def run_hysteresis(
    probabilities: Sequence[float],
    config: HysteresisConfig = DEPLOYED_HYSTERESIS,
    fp_matches: Sequence[bool] | None = None,
) -> list[tuple[str, float]]:
    """Run the state machine over a whole file. One result per frame."""
    machine = Hysteresis.from_config(config)
    out: list[tuple[str, float]] = []
    for i, p in enumerate(probabilities):
        matched = False if fp_matches is None else bool(fp_matches[i])
        out.append(machine.step(float(p), fp_match=matched))
    return out


def scores_to_intervals(
    frame_starts: Sequence[float],
    probabilities: Sequence[float],
    *,
    config: HysteresisConfig = DEPLOYED_HYSTERESIS,
    fp_matches: Sequence[bool] | None = None,
    duration: float | None = None,
    window: float = WIN,
) -> list[AdInterval]:
    """Hysteresis over frame scores, then merged ``[start, end)`` ad intervals."""
    traced = run_hysteresis(probabilities, config, fp_matches)
    states = [state for state, _smoothed in traced]
    return states_to_intervals(frame_starts, states, window=window, duration=duration)


class Model:
    """Scaler + logistic regression on PANNs CNN14 embeddings (or light features).

    The pickle is the AdSkipper bundle ``dict(kind, scaler, clf, cfg)``:

    * ``kind="panns"`` — 2048-d embedding (the deployed model)
    * ``kind="panns_emb_clip"`` — embedding concatenated with the 527-d clipwise head
    * ``kind="light"`` — handcrafted mel features, no checkpoint required

    Load only trusted pickles. ``ad_clf.pkl`` is a scikit-learn object graph.
    """

    def __init__(
        self,
        classifier_path: str | Path,
        panns_checkpoint: str | Path | None = None,
        threads: int = 2,
        device: str = "cpu",
        batch_size: int = 8,
    ):
        path = Path(classifier_path)
        if not str(classifier_path) or not path.is_file():
            raise AdDetectionUnavailable(
                f"ad classifier not found at {classifier_path or '(empty path)'}. "
                "Set AD_CLASSIFIER_PATH to models/ad_clf.pkl from shimonShouei/adskipper."
            )
        try:
            with path.open("rb") as fh:
                bundle = pickle.load(fh)
        except (
            OSError,
            pickle.UnpicklingError,
            AttributeError,
            EOFError,
            ImportError,
            ModuleNotFoundError,
        ) as exc:
            raise AdDetectionUnavailable(f"could not read ad classifier {path}: {exc}") from exc
        if not isinstance(bundle, dict) or "clf" not in bundle or "scaler" not in bundle:
            raise AdDetectionUnavailable(
                f"{path} is not an AdSkipper classifier bundle (expected keys clf, scaler, kind)"
            )
        self.bundle = bundle
        self.cfg = dict(bundle.get("cfg") or {})
        self.kind = str(bundle.get("kind") or "panns")
        self.batch_size = max(1, int(batch_size))
        self.panns = None
        if self.kind.startswith("panns"):
            if not panns_checkpoint:
                raise AdDetectionUnavailable(
                    "PANNs CNN14 checkpoint is required for this classifier. "
                    "Set AD_PANNS_CHECKPOINT to Cnn14_mAP=0.431.pth "
                    "(https://zenodo.org/records/3987831)."
                )
            from talk_show_analyzer.ads.audio import Panns

            try:
                self.panns = Panns(panns_checkpoint, threads=threads, device=device)
            except AdDetectionUnavailable:
                raise
            except ImportError as exc:
                raise AdDetectionUnavailable(
                    "PANNs embedder is not installed "
                    f"({exc}). pip install -e '.[ads]' in an environment that has torch."
                ) from exc

    def feats(self, frames: np.ndarray) -> np.ndarray:
        if self.kind == "light":
            return np.stack([light_feats(frame) for frame in frames])
        if self.panns is None:
            raise AdDetectionUnavailable(f"no embedder for classifier kind {self.kind!r}")
        embedding, clipwise = self.panns.embed(frames)
        if self.kind == "panns_emb_clip":
            return np.hstack([embedding, clipwise])
        return embedding

    def predict_frames(self, frames: np.ndarray) -> np.ndarray:
        """Probability of ad for each row of ``frames``. Empty input → empty output."""
        frames = np.asarray(frames, np.float32)
        if len(frames) == 0:
            return np.zeros(0, np.float64)
        chunks: list[np.ndarray] = []
        for start in range(0, len(frames), self.batch_size):
            batch = frames[start : start + self.batch_size]
            transformed = self.bundle["scaler"].transform(self.feats(batch))
            proba = self.bundle["clf"].predict_proba(transformed)[:, 1]
            chunks.append(np.asarray(proba, np.float64))
        return np.concatenate(chunks)

    def predict(self, chunk: np.ndarray) -> float:
        """Score the last 2 s of a 16 kHz mono chunk. Shorter audio is zero-padded."""
        from talk_show_analyzer.ads.audio import SR

        n = int(SR * WIN)
        samples = np.asarray(chunk, np.float32).reshape(-1)[-n:]
        if len(samples) < n:
            samples = np.pad(samples, (n - len(samples), 0))
        return float(self.predict_frames(samples[None])[0])
