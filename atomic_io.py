"""Crash-safe atomic file helpers, including Windows sharing-violation retries."""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import threading
import time
import uuid
from typing import Any


def replace_with_retry(source: str | Path, destination: str | Path, *, attempts: int = 40) -> None:
    """Atomically replace destination, retrying transient Windows/AV file locks."""
    source = Path(source)
    destination = Path(destination)
    last_error: OSError | None = None
    for attempt in range(max(1, int(attempts))):
        try:
            os.replace(source, destination)
            return
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            transient = isinstance(exc, PermissionError) or winerror in {5, 32, 33} or exc.errno in {
                errno.EACCES, errno.EPERM, errno.EBUSY,
            }
            if not transient or attempt + 1 >= attempts:
                raise
            last_error = exc
            time.sleep(min(0.05 * (1 + attempt // 4), 0.25))
    if last_error is not None:
        raise last_error


def atomic_write_text(path: str | Path, content: str, *, encoding: str = "utf-8", attempts: int = 40) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temp.open("x", encoding=encoding, newline="") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        replace_with_retry(temp, path, attempts=attempts)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def atomic_write_json(
    path: str | Path,
    data: Any,
    *,
    ensure_ascii: bool = False,
    indent: int = 2,
    attempts: int = 40,
) -> None:
    content = json.dumps(data, ensure_ascii=ensure_ascii, indent=indent) + "\n"
    atomic_write_text(path, content, attempts=attempts)
