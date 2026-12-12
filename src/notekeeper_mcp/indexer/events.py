"""The watchdog event handler: filesystem events -> vault-relative paths -> the loop.

It runs on watchdog's observer thread, so its handler may never `await`: it only checks
the path and `call_soon_threadsafe`s a vault-relative path to the loop, where the
debounce timers live (`indexer.watcher.WatcherService`).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler

from notekeeper_core.models import PathEscapeError
from notekeeper_core.path_jail import MD_SUFFIX, to_vault_relative

# `.trash` must never be indexed: `delete_note` moves files there, and trash would
# resurface deleted notes in search.
EXCLUDED_DIR_NAMES: frozenset[str] = frozenset({".git", ".obsidian", ".trash"})


def _is_excluded(rel_path: str) -> bool:
    """True when any *ancestor* segment is a blocked dot-directory."""
    return not EXCLUDED_DIR_NAMES.isdisjoint(Path(rel_path).parts[:-1])


class _DebounceHandler(FileSystemEventHandler):
    """Forwards vault-relative paths into the loop. Runs on watchdog's OS thread."""

    def __init__(
        self, loop: asyncio.AbstractEventLoop, root: Path, fire: Callable[[str], None]
    ) -> None:
        self._loop = loop
        self._root = root
        self._fire = fire

    def on_moved(self, event: FileSystemEvent) -> None:
        # A rename is a delete of `src_path` plus a create of `dest_path` in one event.
        self._handle(event)
        self._emit(event.dest_path)

    def _handle(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._emit(event.src_path)

    def _emit(self, raw: bytes | str) -> None:
        # watchdog annotates paths as `bytes | str`; the inotify observer sends `str`.
        path = Path(raw.decode(errors="replace") if isinstance(raw, bytes) else raw)
        if path.suffix.lower() != MD_SUFFIX:
            return
        try:
            rel = to_vault_relative(self._root, path)
        except PathEscapeError:
            return
        if _is_excluded(rel):
            return
        self._loop.call_soon_threadsafe(self._fire, rel)

    # Created, modified and deleted events all carry the path in `src_path`.
    on_created = _handle
    on_modified = _handle
    on_deleted = _handle
