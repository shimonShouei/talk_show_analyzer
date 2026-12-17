"""Errors for optional audio ad detection."""


class AdDetectionUnavailable(RuntimeError):
    """Ad detection cannot run, and the pipeline should continue without it.

    Raised when the classifier weights are missing, the audio cannot be
    decoded, or an optional dependency such as the PANNs embedder is not
    installed. Callers treat this as "no intervals" rather than a failed run.
    """
