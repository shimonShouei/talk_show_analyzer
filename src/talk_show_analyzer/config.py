"""Configuration for talk show analyzer."""

from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings
from pydantic import field_validator


class Settings(BaseSettings):
    """App configuration from environment variables."""

    # Database
    database_url: str = "postgresql://localhost/talk_show_analyzer"

    # Audio
    audio_format: str = "mp3"
    audio_bitrate: str = "128k"
    audio_sample_rate: int = 16000
    audio_channels: int = 1

    # Transcription
    whisper_model: str = "large-v3"  # tiny, base, small, medium, large, large-v3
    whisper_device: str = "auto"  # cuda, cpu, auto
    whisper_compute_type: str = "float16"  # float16, float32, int8, etc
    whisper_beam_size: int = 5  # Higher = better quality, slower
    whisper_vad_min_silence_ms: int = 500  # Silence duration for VAD (tuned for radio)
    diarization_enabled: bool = True

    # Pyannote config
    pyannote_device: str = "auto"  # cuda, cpu, auto
    pyannote_num_speakers: Optional[int] = None  # Auto-detect if None

    # Speaker identification: acoustic merge + naming moments
    acoustic_merge_enabled: bool = True
    acoustic_merge_threshold: float = 0.7  # cosine similarity; sklearn distance = 1 - threshold
    naming_moment_context_segments: int = 3
    naming_moment_max_total: int = 60

    # HuggingFace token for Pyannote models
    hf_token: str = ""

    # API
    anthropic_api_key: str = ""

    # Storage
    output_dir: Path = Path("./data")
    s3_bucket: Optional[str] = None
    gcs_bucket: Optional[str] = None

    # Logging
    log_level: str = "INFO"

    # Reference speaker registry (pre-computed voice embeddings for known hosts/guests)
    reference_registry_path: str = "data/voice_samples/registry.json"
    reference_match_threshold: float = 0.75  # cosine similarity threshold

    # Audio ad detection (AdSkipper). Off by default: the pipeline is unchanged
    # when this is false or when the weights are not installed.
    # mode=exclude skips ad audio before Whisper; mode=mark transcribes the
    # whole file and then drops segments that fall mostly inside an ad.
    ad_detection_enabled: bool = False
    ad_detection_mode: str = "exclude"
    ad_classifier_path: str = ""  # ad_clf.pkl from shimonShouei/adskipper
    ad_fingerprint_path: str = ""  # optional fp_library.pkl; classifier-only if missing
    ad_panns_checkpoint: str = ""  # Cnn14_mAP=0.431.pth
    ad_panns_device: str = "cpu"
    ad_panns_threads: int = 2
    ad_panns_batch_size: int = 8
    # None → classifier pickle cfg, then the deployed defaults
    # (thr_on 0.97, thr_off 0.728, smooth 7, enter 2s, exit 4s).
    ad_thr_on: Optional[float] = None
    ad_thr_off: Optional[float] = None
    ad_smooth: Optional[int] = None
    ad_enter_seconds: Optional[float] = None
    ad_exit_seconds: Optional[float] = None
    ad_fp_hold_seconds: Optional[float] = None
    ad_fp_min_votes: Optional[int] = None
    ad_fp_max_tail_seconds: Optional[float] = None
    ad_fp_buffer_seconds: Optional[float] = None
    # Drop a transcript segment in mark mode when at least this fraction
    # of it overlaps an ad. 0.5 keeps segments that are mostly show content.
    ad_segment_drop_overlap: float = 0.5

    @field_validator("pyannote_num_speakers", mode="before")
    @classmethod
    def validate_num_speakers(cls, v):
        """Convert empty string to None."""
        if v == "" or v is None:
            return None
        return int(v) if v else None

    @field_validator("ad_detection_mode", mode="before")
    @classmethod
    def validate_ad_detection_mode(cls, v):
        if v is None or v == "":
            return "exclude"
        mode = str(v).strip().lower()
        if mode not in {"exclude", "mark"}:
            raise ValueError("ad_detection_mode must be 'exclude' or 'mark'")
        return mode

    @field_validator(
        "ad_thr_on",
        "ad_thr_off",
        "ad_smooth",
        "ad_enter_seconds",
        "ad_exit_seconds",
        "ad_fp_hold_seconds",
        "ad_fp_min_votes",
        "ad_fp_max_tail_seconds",
        "ad_fp_buffer_seconds",
        mode="before",
    )
    @classmethod
    def blank_ad_override_is_none(cls, v):
        """Empty env vars mean 'use the deployed / pickle default'."""
        if v is None or v == "":
            return None
        return v

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
