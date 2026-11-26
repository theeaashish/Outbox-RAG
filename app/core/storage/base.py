from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import BinaryIO


@dataclass(frozen=True, slots=True)
class StoredObjectMetadata:
    """Metadata reported by the configured object storage backend."""

    size: int
    content_type: str | None
    etag: str | None


class StorageService(ABC):
    """Abstract interface for application object storage."""

    @abstractmethod
    def save(self, key: str, content: bytes) -> None:
        """Persist content at the given storage key."""
        raise NotImplementedError

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete the object at the given storage key if it exists."""
        raise NotImplementedError

    @abstractmethod
    def head(self, key: str) -> StoredObjectMetadata:
        """Return metadata for the object at the given storage key."""
        raise NotImplementedError

    @abstractmethod
    def read(self, key: str) -> bytes:
        """Read object content from the given storage key."""
        raise NotImplementedError

    def download_to_file(self, key: str, destination: BinaryIO) -> None:
        """Stream an object into a writable binary file.

        The default preserves compatibility for simple adapters. Production
        adapters override it so large objects are not buffered in memory.
        """

        destination.write(self.read(key))

    def save_file(self, key: str, source: BinaryIO) -> None:
        """Persist a readable binary file at the given key.

        The default preserves compatibility for simple adapters. Production
        adapters override it so large objects are not buffered in memory.
        """

        source.seek(0)
        self.save(key, source.read())

    @abstractmethod
    def delete_prefix(self, prefix: str) -> None:
        """Delete every object whose key belongs to the supplied prefix."""
        raise NotImplementedError
