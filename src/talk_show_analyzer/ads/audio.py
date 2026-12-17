"""16 kHz mono loading, 2 s / 1 s-hop framing, and the frozen PANNs CNN14 embedder.

Adapted from AdSkipper's ``common.py``. Checkpoint paths are arguments;
nothing is hardcoded to a machine-local directory.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SR = 16000
WIN = 2.0
HOP = 1.0

# PANNs CNN14 was trained at 32 kHz. Frames are captured at 16 kHz and
# upsampled 2x inside the embedder, matching the AdSkipper training setup.
_PANNS_UPSAMPLE = 2


def load16k(
    path: str | Path, offset: float | None = None, duration: float | None = None
) -> np.ndarray:
    """Decode ``path`` to mono float32 PCM at 16 kHz via ffmpeg."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if offset:
        cmd += ["-ss", str(offset)]
    cmd += ["-i", str(path)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as exc:
        err = (exc.stderr or b"").decode("utf-8", errors="replace")[-400:]
        from talk_show_analyzer.ads.errors import AdDetectionUnavailable

        raise AdDetectionUnavailable(f"ffmpeg could not decode {path}: {err}") from exc
    if not raw:
        return np.zeros(0, np.float32)
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def ensure_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return mono float32 audio at :data:`SR`.

    File decoding already lands on 16 kHz. This covers in-memory samples
    passed by tests or callers that decoded the audio themselves.
    """
    y = np.asarray(samples, np.float32).reshape(-1)
    if sample_rate == SR or len(y) == 0:
        return y
    if sample_rate <= 0:
        from talk_show_analyzer.ads.errors import AdDetectionUnavailable

        raise AdDetectionUnavailable(f"invalid sample rate {sample_rate}")
    n = round(len(y) * SR / sample_rate)
    if n <= 0:
        return np.zeros(0, np.float32)
    x_old = np.linspace(0.0, 1.0, num=len(y), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    return np.interp(x_new, x_old, y).astype(np.float32)


def frame_audio(
    y: np.ndarray, sr: int = SR, win: float = WIN, hop: float = HOP
) -> tuple[np.ndarray, np.ndarray]:
    """Slice ``y`` into ``(n_frames, win_samples)`` and frame start times in seconds.

    A frame shorter than ``win`` is dropped. With the deployed 2 s window and
    1 s hop, frame ``i`` covers audio ``[i, i + 2)`` seconds.
    """
    n = int(sr * win)
    h = int(sr * hop)
    if len(y) < n:
        return np.zeros((0, n), np.float32), np.zeros(0, np.float64)
    k = 1 + (len(y) - n) // h
    idx = np.arange(n)[None, :] + h * np.arange(k)[:, None]
    starts = np.arange(k, dtype=np.float64) * (h / sr)
    return y[idx], starts


def iter_frame_batches(
    y: np.ndarray,
    batch_size: int,
    sr: int = SR,
    win: float = WIN,
    hop: float = HOP,
):
    """Yield ``(start_times, frames)`` without stacking every frame at once."""
    n = int(sr * win)
    h = int(sr * hop)
    if len(y) < n or batch_size < 1:
        return
    k = 1 + (len(y) - n) // h
    hop_s = h / sr
    for i in range(0, k, batch_size):
        js = range(i, min(i + batch_size, k))
        frames = np.stack([y[j * h : j * h + n] for j in js]).astype(np.float32, copy=False)
        starts = np.arange(i, i + len(frames), dtype=np.float64) * hop_s
        yield starts, frames


_mel: np.ndarray | None = None


def light_feats(w: np.ndarray) -> np.ndarray:
    """Cheap handcrafted features for one 2 s frame (numpy + librosa mel filter).

    The deployed classifier is the PANNs embedding model, not this feature
    set. It is kept so a ``kind="light"`` pickle still scores.
    """
    global _mel
    n_fft, hop = 512, 256
    if _mel is None:
        import librosa

        _mel = librosa.filters.mel(sr=SR, n_fft=n_fft, n_mels=40).astype(np.float32)
    if len(w) < n_fft:
        w = np.pad(w, (0, n_fft - len(w)))
    nfr = 1 + (len(w) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(nfr)[:, None]
    window = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(np.fft.rfft(w[idx] * window, axis=1)) ** 2
    mel = np.log(spec @ _mel.T + 1e-8)
    rms = 10 * np.log10(spec.sum(1) + 1e-10)
    flux = np.sqrt((np.diff(mel, axis=0).clip(0) ** 2).sum(1))
    return np.concatenate(
        [
            mel.mean(0),
            mel.std(0),
            [
                rms.mean(),
                rms.std(),
                np.percentile(rms, 10),
                np.percentile(rms, 90),
                flux.mean(),
                flux.std(),
            ],
        ]
    ).astype(np.float32)


class Panns:
    """Frozen PANNs CNN14 tagger used only as a 2048-d embedder.

    ``panns_inference`` and torch are imported here so the rest of the
    pipeline imports cleanly when ad detection is disabled.
    """

    def __init__(self, checkpoint_path: str | Path, threads: int = 2, device: str = "cpu"):
        import torch
        from panns_inference import AudioTagging

        ckpt = Path(checkpoint_path)
        if not ckpt.is_file():
            from talk_show_analyzer.ads.errors import AdDetectionUnavailable

            raise AdDetectionUnavailable(f"PANNs checkpoint not found: {ckpt}")
        self.threads = max(1, int(threads))
        self._torch = torch
        self.at = AudioTagging(checkpoint_path=str(ckpt), device=device)

    def embed(self, frames16k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(B, 32000)`` at 16 kHz → ``(B, 2048)`` embedding and ``(B, 527)`` clipwise."""
        from scipy.signal import resample_poly

        frames = np.asarray(frames16k, np.float32)
        upsampled = resample_poly(frames, _PANNS_UPSAMPLE, 1, axis=1).astype(np.float32)
        prev = self._torch.get_num_threads()
        self._torch.set_num_threads(self.threads)
        try:
            clip, emb = self.at.inference(upsampled)
        finally:
            self._torch.set_num_threads(prev)
        return np.asarray(emb, np.float32), np.asarray(clip, np.float32)
