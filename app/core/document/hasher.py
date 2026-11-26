from __future__ import annotations

import hashlib
from typing import BinaryIO


class FileHasher:
    """Utility class for file hashing"""

    def hash(self, content: bytes) -> str:
        """Generate the SHA-256 hash of file content"""
        return hashlib.sha256(content).hexdigest()

    def hash_file(self, source: BinaryIO, *, chunk_size: int = 1024 * 1024) -> str:
        """Generate SHA-256 from a seekable file without buffering it in memory."""

        digest = hashlib.sha256()
        source.seek(0)
        while chunk := source.read(chunk_size):
            digest.update(chunk)
        source.seek(0)
        return digest.hexdigest()
