"""Hugging Face Space entry point. The Space runs this file directly.

Limits are tighter than the local defaults because the machine is shared.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.demo import main  # noqa: E402

if __name__ == "__main__":
    main(["--max-upload-mb", "50", "--max-duration", "30", "--max-frames", "1800", "--max-clips", "4"])
