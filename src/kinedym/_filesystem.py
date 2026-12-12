"""Filesystem operations shared by atomic file publishers."""

import os
from pathlib import Path


def sync_directory(path: Path) -> None:
    """Flush directory metadata on platforms with directory descriptors."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
