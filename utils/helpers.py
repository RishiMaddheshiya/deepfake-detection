"""Small shared helpers: temporary files, hashing, formatting."""
from __future__ import annotations

import hashlib
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


@contextmanager
def temporary_file(data: bytes, suffix: str) -> Iterator[Path]:
    """Write bytes to a temporary file and always delete it afterwards."""
    fd, name = tempfile.mkstemp(suffix=f".{suffix.lstrip('.')}")
    path = Path(name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        yield path
    finally:
        path.unlink(missing_ok=True)


def sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def format_timestamp(seconds: float) -> str:
    minutes, secs = divmod(seconds, 60)
    return f"{int(minutes):02d}:{secs:05.2f}"


def format_duration(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms" if seconds < 1 else f"{seconds:.1f} s"
