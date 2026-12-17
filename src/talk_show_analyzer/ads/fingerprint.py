"""Shazam-style landmark library of known ad spots, plus a rolling-buffer matcher.

Peak and hash parameters match AdSkipper (and the talk-show find-repeats
settings it was copied from): 8 kHz, 512/256 STFT. The library pickle is
optional. When it is absent the classifier and hysteresis run on their own.

Pickles written by the AdSkipper repo store the class as ``fingerprint.Library``.
:meth:`Library.load` accepts that module path.
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import BinaryIO

import numpy as np

SR8 = 8000
NFFT = 512
HOP = 256
FPS = SR8 / HOP
FMIN = 8
FMAX = 200
FANOUT = 5
DTMAX = 40
DFMAX = 40
NBR = 13

_LIBRARY_MODULES = {
    "fingerprint",
    "adskipper.fingerprint",
    "src.fingerprint",
}


class _CompatUnpickler(pickle.Unpickler):
    """Resolve AdSkipper's ``fingerprint.Library`` to this class."""

    def find_class(self, module: str, name: str):
        if name == "Library" and module in _LIBRARY_MODULES:
            return Library
        return super().find_class(module, name)


def _peaks(y16: np.ndarray) -> np.ndarray:
    from scipy.ndimage import maximum_filter
    from scipy.signal import resample_poly

    y = resample_poly(np.asarray(y16, np.float32), 1, 2).astype(np.float32) * 32768
    n = (len(y) - NFFT) // HOP + 1
    if n <= NBR:
        return np.zeros((0, 2), np.int64)
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    window = np.hanning(NFFT)
    spec = np.abs(np.fft.rfft(y[idx] * window, axis=1))
    spec = np.log1p(spec[:, FMIN:FMAX])
    local_max = maximum_filter(spec, size=(NBR, NBR), mode="constant")
    threshold = np.median(spec, axis=1, keepdims=True) + 1.0
    times, freqs = np.nonzero((spec == local_max) & (spec > threshold) & (spec > 0.5))
    order = np.lexsort((freqs, times))
    return np.stack([times[order], freqs[order]], 1).astype(np.int64)


def _hashes(peaks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(peaks) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    times, freqs = peaks[:, 0], peaks[:, 1]
    packed: list[np.ndarray] = []
    anchors: list[np.ndarray] = []
    for k in range(1, 4 * FANOUT):
        if k >= len(times):
            break
        dt = times[k:] - times[:-k]
        df = freqs[k:] - freqs[:-k]
        ok = (dt > 0) & (dt <= DTMAX) & (np.abs(df) <= DFMAX)
        packed.append((freqs[:-k][ok] << 14) | ((df[ok] + DFMAX) << 6) | dt[ok])
        anchors.append(times[:-k][ok])
    if not packed:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(packed), np.concatenate(anchors)


class Library:
    """Inverted index of landmark hashes for known advertisement spots."""

    def __init__(self) -> None:
        self.H = np.zeros(0, np.int64)
        self.C = self.H
        self.T = self.H
        self.meta: list = []
        self.last_tail_s = 99.0

    def add(self, y16: np.ndarray, meta) -> None:
        hashes, times = _hashes(_peaks(y16))
        clip_id = len(self.meta)
        self.meta.append(meta)
        self.H = np.r_[self.H, hashes]
        self.T = np.r_[self.T, times]
        self.C = np.r_[self.C, np.full(len(hashes), clip_id)]

    def finalize(self, max_bucket: int = 50) -> None:
        order = np.argsort(self.H, kind="stable")
        self.H, self.T, self.C = self.H[order], self.T[order], self.C[order]
        _unique, inverse, counts = np.unique(self.H, return_inverse=True, return_counts=True)
        keep = counts[inverse] <= max_bucket
        self.H, self.T, self.C = self.H[keep], self.T[keep], self.C[keep]

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path | BinaryIO):
        if isinstance(path, (str, Path)):
            with open(path, "rb") as fh:
                return _CompatUnpickler(fh).load()
        return _CompatUnpickler(path).load()

    def match(self, y16: np.ndarray, dq: int = 2):
        """Return ``(best_votes, clip_meta)`` for a 16 kHz mono buffer."""
        self.last_tail_s = 99.0
        hashes, times = _hashes(_peaks(y16))
        if not len(hashes) or not len(self.H):
            return 0, None
        lo = np.searchsorted(self.H, hashes, "left")
        hi = np.searchsorted(self.H, hashes, "right")
        counts = hi - lo
        selected = counts > 0
        if not selected.any():
            return 0, None
        query_index = np.repeat(np.nonzero(selected)[0], counts[selected])
        library_index = np.concatenate(
            [np.arange(start, stop) for start, stop in zip(lo[selected], hi[selected])]
        )
        offset = (self.T[library_index] - times[query_index]) // dq
        key = self.C[library_index] * 100000 + offset + 50000
        keys, votes = np.unique(key, return_counts=True)
        best = int(votes.argmax())
        winning = key == keys[best]
        query_times = times[query_index][winning]
        self.last_tail_s = (len(y16) / 16000) - (query_times.max() + DTMAX) / FPS
        return int(votes[best]), self.meta[int(keys[best] // 100000)]

    def active(self, y16: np.ndarray, min_votes: int = 15, max_tail_s: float = 1.5):
        """True when the buffer's most recent audio matches a known ad.

        A hit needs at least ``min_votes`` aligned landmarks, and the match
        must end within ``max_tail_s`` of the buffer (the spot is playing
        now, not a match that finished earlier in the window).
        """
        self.last_tail_s = 99.0
        votes, meta = self.match(y16)
        hit = votes >= min_votes and self.last_tail_s <= max_tail_s
        return hit, votes, meta


def load_library(path: str | Path):
    """Load a library pickle, translating AdSkipper's class path."""
    with open(path, "rb") as fh:
        payload = fh.read()
    return _CompatUnpickler(io.BytesIO(payload)).load()
