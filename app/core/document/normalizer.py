from __future__ import annotations

import re

from app.core.document.models import Block, DocumentMetadata, ParsedDocument

# Strip NUL bytes, non-printable C0/DEL control characters (keeping \t and \n),
# and lone UTF-16 surrogates that PostgreSQL UTF-8 text fields reject.
_INVALID_TEXT_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]")


class DocumentNormalizer:
    """Apply deterministic, representation-only cleanup to parsed documents."""

    @staticmethod
    def _clean_text(text: str) -> str:
        # Normalize line endings before stripping control characters so \r becomes \n.
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        return _INVALID_TEXT_CHARS_RE.sub("", normalized).strip()

    def normalize(self, document: ParsedDocument) -> ParsedDocument:
        """Return a normalized document without changing semantic provenance."""

        normalized_blocks: list[Block] = []

        for block in document.blocks:
            text = self._clean_text(block.text)
            if not text:
                continue

            normalized_blocks.append(
                Block(
                    type=block.type,
                    text=text,
                    page_number=block.page_number,
                    block_index=block.block_index,
                )
            )

        title = (
            self._clean_text(document.metadata.title) or None
            if document.metadata.title is not None
            else None
        )

        return ParsedDocument(
            metadata=DocumentMetadata(
                title=title,
                page_count=document.metadata.page_count,
            ),
            blocks=tuple(normalized_blocks),
        )
