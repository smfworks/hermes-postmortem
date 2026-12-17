"""Saved reports on disk, under the plugin's own data directory.

Layout (all inside Hermes' plugin data dir for this plugin, never in the repo):
    state.json          {"next_id": <int>}       id counter, monotonic, ids never reused
    reports/001.json    one record per report    (schema_version, report, dropped, rule_applied)
    reports/001.md      rendered Markdown one-pager

Writes are atomic (temp file + os.replace in the same directory). A corrupt JSON file
is skipped by list() and load() returns None; it never crashes a command.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

PLUGIN_NAME = "hermes-postmortem"
SCHEMA_VERSION = 1
_ID_LOCK_NAME = ".allocate.lock"
_ID_LOCK_WAIT_SECONDS = 10.0
_ID_LOCK_STALE_SECONDS = 30.0


@contextmanager
def _directory_lock(lock_path: Path, *, wait: float, stale: float) -> Iterator[None]:
    """Exclusive lock file, so read-modify-write of the id counter is safe across callers.

    O_CREAT|O_EXCL makes exactly one caller win create; the others wait. A lock file
    older than ``stale`` seconds is assumed abandoned (a crashed process) and removed.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + wait
    while True:
        try:
            handle = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            try:
                stale_enough = time.time() - lock_path.stat().st_mtime > stale
            except OSError:
                stale_enough = False
            if stale_enough:
                try:
                    lock_path.unlink()
                    continue
                except OSError:
                    pass
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for the lock at {lock_path}")
            time.sleep(0.02)
        else:
            os.close(handle)
            break
    try:
        yield
    finally:
        try:
            lock_path.unlink()
        except OSError:
            pass


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class ReportStore:
    def __init__(self, root: Any = None) -> None:
        self._root = Path(root) if root is not None else None

    @property
    def root(self) -> Path:
        if self._root is None:
            from plugins.plugin_storage import plugin_data_dir

            return Path(plugin_data_dir(PLUGIN_NAME))
        return self._root

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"

    @property
    def state_path(self) -> Path:
        return self.root / "state.json"

    def json_path(self, report_id: int) -> Path:
        return self.reports_dir / f"{int(report_id):03d}.json"

    def markdown_path(self, report_id: int) -> Path:
        return self.reports_dir / f"{int(report_id):03d}.md"

    # ------------------------------------------------------------------ ids

    def _read_state(self) -> dict[str, Any]:
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("next_id"), int):
                return {"next_id": loaded["next_id"]}
        except (OSError, ValueError):
            pass
        return {"next_id": 1}

    def _highest_existing(self) -> int:
        highest = 0
        if self.reports_dir.exists():
            for child in self.reports_dir.glob("*.json"):
                if child.stem.isdigit():
                    highest = max(highest, int(child.stem))
        return highest

    def allocate_id(self) -> int:
        lock_path = self.root / _ID_LOCK_NAME
        with _directory_lock(lock_path, wait=_ID_LOCK_WAIT_SECONDS, stale=_ID_LOCK_STALE_SECONDS):
            state = self._read_state()
            report_id = max(state["next_id"], self._highest_existing() + 1)
            _atomic_write_text(self.state_path, json.dumps({"next_id": report_id + 1}) + "\n")
            return report_id

    # -------------------------------------------------------------- records

    def save(self, record: dict[str, Any]) -> dict[str, Any]:
        """Allocate an id, then render the one-pager from the stored record.

        The markdown is rendered after the id is assigned, so the footer carries the
        real report number on the first write (not just after a later `update`).
        """
        from .report import render_markdown

        stored = dict(record)
        stored_id = self.allocate_id()
        stored["id"] = stored_id
        stored["schema_version"] = SCHEMA_VERSION
        _atomic_write_text(self.json_path(stored_id), json.dumps(stored, ensure_ascii=False, indent=2) + "\n")
        _atomic_write_text(self.markdown_path(stored_id), render_markdown(stored) + "\n")
        return stored

    def update(self, record: dict[str, Any]) -> dict[str, Any]:
        from .report import render_markdown

        report_id = int(record["id"])
        _atomic_write_text(
            self.json_path(report_id), json.dumps(record, ensure_ascii=False, indent=2) + "\n"
        )
        _atomic_write_text(self.markdown_path(report_id), render_markdown(record) + "\n")
        return record

    def load(self, report_id: int) -> dict[str, Any] | None:
        path = self.json_path(report_id)
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(loaded, dict) or not isinstance(loaded.get("report"), dict):
            return None
        if "id" not in loaded:
            loaded["id"] = int(report_id)
        return loaded

    def list(self) -> tuple[list[dict[str, Any]], int]:
        """Return (records sorted by id, number of unreadable files skipped)."""
        if not self.reports_dir.exists():
            return [], 0
        records: list[dict[str, Any]] = []
        skipped = 0
        for path in sorted(self.reports_dir.glob("*.json")):
            if not path.stem.isdigit():
                continue
            record = self.load(int(path.stem))
            if record is None:
                skipped += 1
            else:
                records.append(record)
        records.sort(key=lambda entry: int(entry.get("id", 0)))
        return records, skipped

    def delete(self, report_id: int) -> bool:
        removed = False
        for path in (self.json_path(report_id), self.markdown_path(report_id)):
            try:
                path.unlink()
                removed = True
            except FileNotFoundError:
                pass
            except OSError:
                pass
        return removed
