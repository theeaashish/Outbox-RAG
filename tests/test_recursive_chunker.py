from __future__ import annotations

import random

import pytest

from app.core.ai.chunking.recursive import DocumentAwareChunker
from app.core.document.models import Block, BlockType, DocumentMetadata, ParsedDocument


def _block(text: str, index: int, page: int | None = 1) -> Block:
    return Block(
        type=BlockType.PARAGRAPH,
        text=text,
        page_number=page,
        block_index=index,
    )


def _document(*blocks: Block) -> ParsedDocument:
    return ParsedDocument(
        metadata=DocumentMetadata(title=None, page_count=None),
        blocks=tuple(blocks),
    )


def test_overlap_snaps_to_word_boundary_instead_of_slicing_mid_word() -> None:
    chunker = DocumentAwareChunker(chunk_size=50, chunk_overlap=20)
    first = "The quick brown fox jumps over the lazy dog again"
    second = "Second block text here"

    chunks = chunker.split(_document(_block(first, 0), _block(second, 1)))

    assert len(chunks) == 2
    assert chunks[0].content == first
    # The raw 20-char suffix would be "r the lazy dog again"; the overlap must
    # snap forward to "the lazy dog again" instead of starting mid-word.
    assert chunks[1].content == f"the lazy dog again\n\n{second}"
    assert chunks[1].source_block_indexes == (0, 1)
    assert all(len(chunk.content) <= 50 for chunk in chunks)


def test_partial_suffix_without_whitespace_boundary_is_skipped() -> None:
    chunker = DocumentAwareChunker(chunk_size=50, chunk_overlap=20)
    first = "Authentication requires careful token handling."
    second = "Rotation policies reduce the blast radii"

    chunks = chunker.split(_document(_block(first, 0), _block(second, 1)))

    assert len(chunks) == 2
    assert chunks[0].content == first
    # The 8-char budget lands inside "handling." with no whitespace boundary;
    # the mid-word fragment must be dropped, not carried into the next chunk.
    assert chunks[1].content == second
    assert chunks[1].source_block_indexes == (1,)
    assert "andling" not in chunks[1].content


def test_whitespace_only_overlap_suffix_is_never_emitted() -> None:
    chunker = DocumentAwareChunker(chunk_size=50, chunk_overlap=20)
    first = "Word" + " " * 40
    second = "Rotation reduces leak impact."

    chunks = chunker.split(_document(_block(first, 0), _block(second, 1)))

    assert len(chunks) == 2
    assert chunks[0].content == first
    assert chunks[1].content == second
    assert all(chunk.content.strip() for chunk in chunks)


def test_overlap_is_bounded_by_chunk_overlap_and_remaining_space() -> None:
    chunker = DocumentAwareChunker(chunk_size=100, chunk_overlap=20)
    first = ("word " * 18).strip()
    second = ("text " * 10).strip()

    chunks = chunker.split(_document(_block(first, 0), _block(second, 1)))

    assert len(chunks) == 2
    assert chunks[0].content == first
    assert chunks[1].content.endswith(second)
    assert len(chunks[1].content) <= 20 + 2 + len(second)
    assert len(chunks[1].content) <= 100


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(50, 20), (100, 20), (64, 0), (80, 79)],
)
def test_split_invariants_hold_across_configurations(
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    rng = random.Random(42)
    words = [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "epsilon",
        "zeta",
        "eta",
        "theta",
        "iota",
        "kappa",
        "authentication",
        "token",
        "rotation",
    ]
    blocks = tuple(
        _block(
            " ".join(rng.choice(words) for _ in range(rng.randint(3, 30))),
            index,
            page=(index // 5) + 1,
        )
        for index in range(40)
    )
    chunker = DocumentAwareChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = chunker.split(_document(*blocks))

    assert chunks
    covered_indexes: set[int] = set()
    for position, chunk in enumerate(chunks):
        assert len(chunk.content) <= chunk_size
        assert chunk.content.strip()
        assert chunk.chunk_index == position
        assert chunk.source_block_indexes == tuple(sorted(chunk.source_block_indexes))
        covered_indexes.update(chunk.source_block_indexes)
    assert covered_indexes == {block.block_index for block in blocks}


def test_oversized_block_is_still_split_into_valid_pieces() -> None:
    chunker = DocumentAwareChunker(chunk_size=50, chunk_overlap=10)
    oversized = ("longword " * 15).strip()

    chunks = chunker.split(_document(_block(oversized, 0)))

    assert len(chunks) >= 2
    assert all(len(chunk.content) <= 50 for chunk in chunks)
    assert all(chunk.content.strip() for chunk in chunks)
    assert all(chunk.source_block_indexes == (0,) for chunk in chunks)


def test_empty_document_yields_no_chunks() -> None:
    chunker = DocumentAwareChunker(chunk_size=50, chunk_overlap=20)

    assert chunker.split(_document()) == ()
