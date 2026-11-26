from __future__ import annotations

import io
import logging
from pathlib import Path

import pytest

from app.core.exceptions import StorageException, TransientStorageException
from app.core.storage.local import LocalFilesystemStorage


class _BrokenReader(io.BytesIO):
    """Binary reader that fails with a non-OSError mid-copy."""

    def read(self, size: int | None = -1) -> bytes:
        raise ValueError("reader exploded")


def test_save_file_removes_temp_file_when_reader_raises_non_oserror(
    tmp_path: Path,
) -> None:
    storage = LocalFilesystemStorage(root_directory=str(tmp_path))
    source = _BrokenReader(b"payload")

    with pytest.raises(StorageException) as exc_info:
        storage.save_file("docs/broken.bin", source)

    assert not isinstance(exc_info.value, TransientStorageException)
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert not (tmp_path / "docs" / "broken.bin").exists()
    assert list((tmp_path / "docs").iterdir()) == []


def test_save_file_removes_temp_file_when_seek_raises_on_closed_stream(
    tmp_path: Path,
) -> None:
    storage = LocalFilesystemStorage(root_directory=str(tmp_path))
    source = io.BytesIO(b"payload")
    source.close()

    with pytest.raises(StorageException) as exc_info:
        storage.save_file("docs/closed.bin", source)

    assert not isinstance(exc_info.value, TransientStorageException)
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert list((tmp_path / "docs").iterdir()) == []


def test_save_file_removes_temp_file_on_transient_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage = LocalFilesystemStorage(root_directory=str(tmp_path))

    def failing_replace(src: str, dst: str) -> None:
        raise TimeoutError("filesystem busy")

    monkeypatch.setattr("app.core.storage.local.os.replace", failing_replace)

    with pytest.raises(TransientStorageException):
        storage.save_file("docs/busy.bin", io.BytesIO(b"payload"))

    assert not (tmp_path / "docs" / "busy.bin").exists()
    assert list((tmp_path / "docs").iterdir()) == []


def test_save_file_persists_content_atomically_without_temp_leftovers(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    storage = LocalFilesystemStorage(root_directory=str(tmp_path))
    source = io.BytesIO(b"streamed payload")

    with caplog.at_level(logging.INFO, logger="app.core.storage.local"):
        storage.save_file("docs/ok.bin", source)

    assert (tmp_path / "docs" / "ok.bin").read_bytes() == b"streamed payload"
    assert list((tmp_path / "docs").glob("*.tmp")) == []
    assert storage.read("docs/ok.bin") == b"streamed payload"
    assert any(
        record.message == "Stored file"
        and getattr(record, "path", None) == "docs/ok.bin"
        for record in caplog.records
    )
