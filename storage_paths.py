"""Storage layout only. Importing this module never creates or scans data directories."""
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("S2S_DATA") or PROJECT / "dataset")
PREPARED = DATA / "V2.0"
SELECTION = PREPARED / "selection"
FEATURES = Path(os.environ.get("S2S_FEATURE_CACHE") or "G:/sign2speech/dataset/V2.0")
VALIDATION_FEATURES = PREPARED / "features" / "validation"
TEST_FEATURES = PREPARED / "features" / "test"
_write_root = None


def set_cache_destination(directory):
    """Select the volume monitored by all writer threads in this worker process."""
    global _write_root
    _write_root = Path(directory)


def cache_free():
    # The cache directory might not exist until the first authorized run.
    target = _write_root or FEATURES
    while not target.exists() and target != target.parent:
        target = target.parent
    return shutil.disk_usage(target).free


@lru_cache(maxsize=1)
def source_disk():
    """Find the Windows physical disk for the source drive once per process."""
    drive = DATA.drive
    if os.name != "nt" or len(drive) != 2 or not drive[0].isalpha():
        return None
    try:
        number = subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             "(Get-Partition -DriveLetter $env:S2S_SOURCE_LETTER -ErrorAction Stop).DiskNumber"],
            env={**os.environ, "S2S_SOURCE_LETTER": drive[0]},
            creationflags=subprocess.CREATE_NO_WINDOW, text=True, timeout=10,
            stderr=subprocess.DEVNULL,
        ).strip()
        return f"PhysicalDrive{int(number)}"
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
