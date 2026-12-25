"""Cross-process (and cross-thread) advisory file lock shared by JSON stores.

The OS releases the lock automatically if the owning process crashes, so a
fixed lock file is safe. Used by the neuroplayer registry and the map manifest
so that read-modify-write cycles from several processes (trainer, dashboard,
map generator) cannot silently overwrite each other's updates.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import os
import threading
import time

_guard = threading.Lock()
_thread_locks: dict[str, threading.RLock] = {}


def thread_lock_for(lock_path: str | Path) -> threading.RLock:
    key = os.path.normcase(str(Path(lock_path).resolve()))
    with _guard:
        return _thread_locks.setdefault(key, threading.RLock())


@contextmanager
def interprocess_lock(lock_path: str | Path, timeout_seconds: float = 60.0):
    """Hold an exclusive lock on ``lock_path`` (created if missing)."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with thread_lock_for(lock_path):
        with lock_path.open("a+b") as handle:
            deadline = time.monotonic() + float(timeout_seconds)
            if os.name == "nt":
                import msvcrt
                handle.seek(0, os.SEEK_END)
                if handle.tell() == 0:
                    handle.write(b"\0")
                    handle.flush()
                while True:
                    handle.seek(0)
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out waiting for lock: {lock_path}")
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                while True:
                    try:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError(f"Timed out waiting for lock: {lock_path}")
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
