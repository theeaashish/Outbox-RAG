"""Writers share a lock file, never a descriptor that can point at an old archive."""

import gzip
import logging
import re
import shutil
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

from filelock import FileLock


class LogFile(logging.Handler):
    """Rotating, lock-coordinated file handler with optional gzip archiving."""

    def __init__(
        self, path: Path, zone: ZoneInfo, max_bytes: int, days: int, compress: bool
    ):
        """Initialize the log file, archive directory, and initial retention check."""

        super().__init__()

        self.path = path
        self.archive = path.parent / "archive"
        self.zone = zone
        self.max_bytes = max_bytes
        self.days = days
        self.compress = compress
        self.checked: date | None = None

        path.parent.mkdir(mode=0o750, parents=True, exist_ok=True)
        self.archive.mkdir(mode=0o750, exist_ok=True)

        with FileLock(path.with_suffix(".lock"), timeout=5):
            if not path.exists():
                path.touch(mode=0o640)

            self._prune(datetime.now(self.zone).date())

    def emit(self, record: logging.LogRecord) -> None:
        """Write a formatted log record with daily/size rotation and safe error handling."""

        try:
            data = (self.format(record) + "\n").encode("utf-8", "backslashreplace")
            rotated = None

            with FileLock(self.path.with_suffix(".lock"), timeout=5):
                today = datetime.now(self.zone).date()

                if not self.path.exists():
                    self.path.touch(mode=0o640)

                stat = self.path.stat()
                day = datetime.fromtimestamp(stat.st_mtime, self.zone).date()

                if stat.st_size and (
                    day < today or stat.st_size + len(data) > self.max_bytes
                ):
                    rotated = self.archive / f"{self.path.stem}.{day}.{uuid4().hex}.log"
                    self.path.rename(rotated)
                    self.path.touch(mode=0o640)

                with self.path.open("ab") as output:
                    output.write(data)

                if self.checked != today:
                    self._prune(today)
                    self.checked = today

            # Release the shared lock before compressing a potentially large file.
            if rotated and self.compress and rotated.exists():
                compressed = rotated.with_suffix(".log.gz")
                compressed.touch(mode=0o640, exist_ok=False)

                with rotated.open("rb") as src, gzip.open(compressed, "wb") as dst:
                    shutil.copyfileobj(src, dst)

                rotated.unlink()

        except (OSError, TimeoutError) as error:
            # logging.handleError prints the raw record, which could contain secrets.
            print(
                f"Could not write {self.path.name} ({type(error).__name__})",
                file=sys.stderr,
            )

    def _prune(self, today: date) -> None:
        """Delete archived log files older than the configured retention window."""

        cutoff = today - timedelta(days=self.days)

        for path in self.archive.glob(f"{self.path.stem}.*.log*"):
            if not re.fullmatch(
                r"(app|worker|error)\.\d{4}-\d{2}-\d{2}\.[0-9a-f]{32}\.log(\.gz)?",
                path.name,
            ):
                continue

            try:
                day = date.fromisoformat(path.name.split(".")[1])
            except ValueError:
                continue

            if day < cutoff:
                path.unlink(missing_ok=True)
