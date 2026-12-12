"""Kernel-held run leases: crashes release ownership without PID heuristics."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


class RunLease:
    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream

    @classmethod
    def acquire(cls, root: Path, run_id: str) -> RunLease | None:
        UUID(run_id)
        directory = root / ".run-owners"
        directory.mkdir(exist_ok=True)
        stream = (directory / run_id).open("a+b")
        try:
            if sys.platform == "win32":
                if stream.tell() == 0:
                    stream.write(b"0")
                    stream.flush()
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            stream.close()
            return None
        return cls(stream)

    def close(self) -> None:
        self._stream.close()
