# Israeli Talk Show Analyzer

Automated daily recording, transcription, and analysis of Israeli radio talk shows (Galatz, 103FM, Kan Reshet Bet).

## Key Features

- **Free speech-to-text**: Faster-Whisper + Pyannote (self-hosted, no API costs)
- **Hebrew support**: Native transcription and analysis
- **Speaker identification**: Cross-speaker LLM name-mention identification (host/guest/caller)
- **Host verification**: Per-station weekly schedule scrapers detect host substitutions
- **Structural segmentation**: Splits each episode into Parts (interview / host_talk / …) for per-part analysis
- **Per-(part, speaker) analysis**: Hate scoring + stance + named Q&A pairs scoped to each interview, not the whole episode
- **Dashboard**: Streamlit multi-page visualization (overview, episodes, guests, topics, sentiment, **parts timeline**)
- **Pipeline**: Checkpoint-based orchestration with DB persistence and resumable recovery

## Architecture

```
[Cron 05:50 IST]
   → [record]            ffmpeg captures stream
   → [detect_ads]        optional AdSkipper intervals (off unless enabled)
   → [transcribe]        Faster-Whisper + Pyannote; ad spans skipped in exclude mode
   → [chunk_analyze]     speakers, structural parts, topics
   → [deferred_resolve]  names still marked unknown
   → [resolve_hosts]     match identified hosts vs. station schedule
   → [enrich_parts]      stance, hate score, named Q&A
   → [store]             persist to SQLite / PostgreSQL
   → [dashboard]         Streamlit
```

**Budget**: ~$0.90/episode for the LLM stages (thematic + Q&A + per-speaker), well under the $2/episode target.

## Setup

### Prerequisites

- Python 3.11 (conda env recommended — see cluster notes below)
- NVIDIA GPU recommended (RTX 3090+ for fp16; CPU-only is ~10x slower)
- HuggingFace account (free, for Pyannote models)
- Anthropic API key (for Claude analysis)
- ffmpeg (for recording and download)

### Install (conda — recommended on clusters)

```bash
conda create -n talk_show -y python=3.11 pytorch torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia
conda activate talk_show
conda install -y -c conda-forge ffmpeg
pip install -e . --no-cache-dir

# Required at runtime on clusters with older system libstdc++
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

cp .env.example .env  # Fill in HF_TOKEN, DATABASE_URL, ANTHROPIC_API_KEY
```

### Database

```bash
# Local / SLURM (no server needed)
DATABASE_URL=sqlite:///./talk_show.db

# Production
DATABASE_URL=postgresql://user:password@db-host/talk_show_analyzer
```

Create / migrate the schema once before processing episodes:

```bash
# Quick path: create_all (SQLite, local dev, SLURM)
python scripts/init_db.py

# Production: alembic-managed migrations
alembic upgrade head
```

## Usage

### Record a live stream

```python
from talk_show_analyzer.recorder import record_station

record_station("103fm", "output.mp3", duration_seconds=3600)
```

### Download a recorded episode

```python
from talk_show_analyzer.recorder import download_episode

# Works with HLS playlists, direct MP3/M4A links, and most media URLs
download_episode(
    url="https://example.com/episode.mp3",
    output_path="episode.mp3",
    referer="https://example.com",  # optional, for geo-gated pages
    use_ffmpeg=True,                 # False → plain HTTP download
)
```

### Transcribe

```python
from talk_show_analyzer.transcription import Transcriber

transcriber = Transcriber(model_size="base", device="auto", enable_diarization=True)
result = transcriber.transcribe_file("episode.mp3", language="he")
print(f"{result.duration/60:.1f} min, {len(result.segments)} segments")
```

### Skip advertisements

Audio-level ad detection is **off by default**, so a normal pipeline run is unchanged. Turn it on only after the weights below are on disk. The detector was trained on Israeli radio (103FM, GLZ, Kan Bet). On a manual 103FM gold hour it scored F1 0.93, caught 96% of ad time, and removed about 1.5% of show content.

Label rules the thresholds assume (do not retune them to "catch more ads"):

- Public-service announcements and sponsored news intros **are** ads.
- Station IDs and station promos **are not** ads.
- Entering an ad takes a score of at least **0.97 for 2 seconds**. Leaving takes **4 seconds under 0.728**. A fingerprint hit on a known spot can force "ad". The late enter leaves a few seconds of the break in the transcript; the slow exit is what trims a little content after the break. That tradeoff is intentional.

```bash
# Classifier + optional fingerprint library, from the private AdSkipper repo
# https://github.com/shimonShouei/adskipper  (models/ad_clf.pkl ~58KB, models/fp_library.pkl ~6MB)
export AD_CLASSIFIER_PATH=/path/to/adskipper/models/ad_clf.pkl
export AD_FINGERPRINT_PATH=/path/to/adskipper/models/fp_library.pkl   # optional

# Frozen PANNs CNN14 checkpoint (not in this repo). panns_inference also
# looks in ~/panns_data/ if you download it there under this exact name.
# https://zenodo.org/records/3987831
wget -O "$HOME/panns_data/Cnn14_mAP=0.431.pth" \
  "https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth?download=1"
export AD_PANNS_CHECKPOINT="$HOME/panns_data/Cnn14_mAP=0.431.pth"

# torch comes from the conda env above. Then:
pip install panns-inference   # or: pip install -e ".[ads]"

export AD_DETECTION_ENABLED=true
export AD_DETECTION_MODE=exclude   # exclude = don't send ad audio to Whisper
                                   # mark    = transcribe everything, then drop
                                   #           segments that are mostly inside an ad
```

`fp_library.pkl` is optional. If the path is empty or the file is missing, the classifier and hysteresis still run. If the classifier or the PANNs checkpoint is missing, the pipeline logs a warning and transcribes the full recording.

Preview intervals without running the rest of the pipeline:

```bash
python scripts/detect_ads.py data/103fm_hour.mp3
```

Create the `ad_intervals` table before the first enabled run (`python scripts/init_db.py` or `alembic upgrade head`).

### Chunk long recordings

```python
from talk_show_analyzer.transcription import chunk_audio

chunks = chunk_audio("long_recording.mp3", chunk_duration_seconds=1500, overlap_seconds=60)
```

## Project Structure

```
talk_show_analyzer/
├── src/talk_show_analyzer/
│   ├── config.py                   # Pydantic settings (env vars)
│   ├── ads/                        # Optional AdSkipper ad intervals (before transcription)
│   ├── recorder/
│   │   ├── capture.py              # Live stream recording via ffmpeg
│   │   ├── downloader.py           # Download recorded episodes by URL
│   │   └── streams.py              # Station registry + health checks
│   ├── transcription/
│   │   ├── transcriber.py          # Faster-Whisper + Pyannote diarization
│   │   ├── chunker.py              # Audio chunking (25-min pieces, 1-min overlap)
│   │   └── speaker_linking.py      # Cross-chunk speaker label merging
│   ├── analysis/
│   │   ├── structural_segmenter.py # Group transcript into Parts (interview/host_talk/…)
│   │   ├── thematic_analyzer.py    # 3-stage topic-first analyzer; runs per-Part
│   │   ├── qa_extractor.py         # Named Q&A pairs per interview Part
│   │   ├── speaker_part_analyzer.py # Per-(Part, speaker) hate score + stance
│   │   ├── utils.py                # Shared utilities (windows, JSON helpers)
│   │   ├── legacy/                 # Deprecated: kept until dashboard fully migrates
│   │   └── prompts/                # Prompt templates for Claude API
│   ├── identification/
│   │   ├── llm_identifier.py       # Cross-speaker LLM name-mention identification
│   │   └── host_resolver.py        # Match identified hosts vs. station schedule
│   ├── recorder/
│   │   ├── capture.py / downloader.py / streams.py
│   │   └── schedules/              # Per-station weekly schedule scrapers (103fm.py)
│   ├── pipeline/
│   │   ├── orchestrator.py         # 7-step pipeline with checkpoint recovery
│   │   └── store.py                # Database persistence
│   ├── dashboard/                  # Streamlit multi-page app (incl. Parts Timeline)
│   ├── models/                     # SQLAlchemy ORM models (incl. PartORM)
│   └── db.py                       # SQLAlchemy engine + session
├── tests/                          # Test suite
│   ├── conftest.py                 # Shared fixtures (transcript loading)
│   ├── test_analysis.py            # Legacy pipeline tests
│   ├── test_dashboard.py           # Dashboard validation
│   ├── test_e2e.py                 # Full E2E pipeline test
│   └── test_speaker_*.py           # Speaker identification tests
├── scripts/                        # Utility scripts
│   ├── init_db.py                  # One-shot Base.metadata.create_all (SQLite dev)
│   ├── run_dashboard.py            # Streamlit dashboard launcher
│   ├── reidentify_speakers.py      # Re-run speaker ID on existing episodes
│   └── example_transcribe.py       # Transcription example
├── slurm/                          # ⭐ Parameterized SLURM job templates
│   ├── run_pipeline.slurm          # Main pipeline (station + duration)
│   ├── run_e2e_test.slurm          # E2E test validation
│   ├── run_gpu_test.slurm          # GPU environment check
│   └── reanalyze.slurm             # Re-analyze episode
├── .claude/                        # Claude Code settings
├── alembic/                        # Database migrations
├── pyproject.toml
├── CLAUDE.md                       # Project guide for Claude Code
└── .env.example
```

## Running on SLURM (BGU Cluster)

```bash
# Run main pipeline: record 103FM for 15 minutes
sbatch --export=STATION=103fm,DURATION=900 slurm/run_pipeline.slurm

# Run Kan Bet for 30 minutes
sbatch --export=STATION=kan_bet,DURATION=1800 slurm/run_pipeline.slurm

# Run E2E tests
sbatch slurm/run_e2e_test.slurm

# Check GPU setup
sbatch slurm/run_gpu_test.slurm

# Re-analyze episode 5
sbatch --export=EPISODE_ID=5 slurm/reanalyze.slurm

# Monitor jobs
squeue -u $USER -l
tail -f slurm_logs/pipeline_<JOBID>.out
```

See `.claude/SLURM_MIGRATION.md` for detailed parameter documentation.

**Supported GPUs**: RTX 3090, 4090, 6000, RTX Pro 6000. GTX 1080 and TITAN Xp (Pascal, sm_61) are unsupported.

## Code Quality

```bash
black src/
ruff check src/
mypy src/
```

## FAQ

**Do I need a GPU?** GPU is highly recommended. RTX 3090 transcribes 5 min of audio in ~4.5 min total (recording + transcription). CPU-only would take ~30-40 min for 4 hrs of audio.

**What about accuracy?** Faster-Whisper matches OpenAI Whisper API quality. Hebrew: ~95-98% character accuracy on clear studio speech. Diarization: ~90-95% for 2-4 speakers in clean audio.

**Can I download instead of record live?** Yes — use `download_episode()` for any podcast/archive URL. It supports HLS playlists and direct file links via ffmpeg.

**Will this work from outside Israel?** Recording live streams requires an Israeli IP (BGU cluster works directly). For episode downloads, a standard IP is usually sufficient.

## References

- [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper)
- [Pyannote speaker diarization](https://github.com/pyannote/pyannote-audio)
- [HuggingFace models](https://huggingface.co/pyannote)
