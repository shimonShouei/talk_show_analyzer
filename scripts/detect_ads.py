"""Print advertisement intervals for one recording.

Uses the same weights and hysteresis as the pipeline. ``AD_DETECTION_ENABLED``
is not required: this script always tries to detect, and exits with status 2
when the classifier or audio is unavailable.

Example:
    export AD_CLASSIFIER_PATH=/path/to/adskipper/models/ad_clf.pkl
    export AD_FINGERPRINT_PATH=/path/to/adskipper/models/fp_library.pkl  # optional
    export AD_PANNS_CHECKPOINT=/path/to/Cnn14_mAP=0.431.pth
    python scripts/detect_ads.py data/103fm_hour.mp3
"""

import json
import sys
from pathlib import Path

from talk_show_analyzer.ads.errors import AdDetectionUnavailable
from talk_show_analyzer.ads.service import detect_ads_in_file


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1 or args[0] in {"-h", "--help"}:
        print(__doc__.strip())
        return 0 if args and args[0] in {"-h", "--help"} else 2
    audio = Path(args[0])
    try:
        intervals = detect_ads_in_file(audio)
    except AdDetectionUnavailable as exc:
        print(f"ad detection unavailable: {exc}", file=sys.stderr)
        return 2
    payload = {
        "audio": str(audio),
        "ad_seconds": sum(iv.duration for iv in intervals),
        "intervals": [
            {"start": iv.start, "end": iv.end, "duration": iv.duration} for iv in intervals
        ],
    }
    json.dump(payload, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
