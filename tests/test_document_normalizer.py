from __future__ import annotations

from app.core.document.models import (
    Block,
    BlockType,
    DocumentMetadata,
    ParsedDocument,
)
from app.core.document.normalizer import DocumentNormalizer


def _make_doc(
    *texts: str,
    title: str | None = "sample.pdf",
) -> ParsedDocument:
    blocks = tuple(
        Block(
            type=BlockType.PARAGRAPH,
            text=text,
            page_number=1,
            block_index=idx,
        )
        for idx, text in enumerate(texts)
    )
    return ParsedDocument(
        metadata=DocumentMetadata(title=title, page_count=1),
        blocks=blocks,
    )


def test_strips_nul_and_control_characters_preserving_tabs_and_newlines() -> None:
    normalizer = DocumentNormalizer()
    doc = _make_doc(
        "binomial distribution.\x00 \x01\tvalue\x05\x06\nnext\x10\x11\x7fline"
    )

    normalized = normalizer.normalize(doc)

    assert len(normalized.blocks) == 1
    assert normalized.blocks[0].text == "binomial distribution. \tvalue\nnextline"


def test_normalizes_line_endings_before_stripping_control_characters() -> None:
    normalizer = DocumentNormalizer()
    doc = _make_doc("line one\r\nline two\rline three")

    normalized = normalizer.normalize(doc)

    assert len(normalized.blocks) == 1
    assert normalized.blocks[0].text == "line one\nline two\nline three"


def test_drops_blocks_containing_only_invalid_chars_and_whitespace() -> None:
    normalizer = DocumentNormalizer()
    doc = _make_doc("  \x00\x01\x05\x7f\t\n  ", "kept text")

    normalized = normalizer.normalize(doc)

    assert len(normalized.blocks) == 1
    assert normalized.blocks[0].text == "kept text"
    assert normalized.blocks[0].block_index == 1


def test_strips_lone_utf16_surrogates() -> None:
    normalizer = DocumentNormalizer()
    doc = _make_doc("before\ud800after\udfff")

    normalized = normalizer.normalize(doc)

    assert len(normalized.blocks) == 1
    assert normalized.blocks[0].text == "beforeafter"


def test_sanitizes_metadata_title_and_clears_if_empty() -> None:
    normalizer = DocumentNormalizer()

    cleaned = normalizer.normalize(_make_doc("body", title="  NIST\x00 Report\r\n"))
    assert cleaned.metadata.title == "NIST Report"

    emptied = normalizer.normalize(_make_doc("body", title="\x00\x01  "))
    assert emptied.metadata.title is None

    absent = normalizer.normalize(_make_doc("body", title=None))
    assert absent.metadata.title is None
