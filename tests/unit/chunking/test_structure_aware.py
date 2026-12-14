import pytest

from docucite.chunking import chunk_blocks, count_tokens
from docucite.domain.entities import ParsedBlock


def _block(text: str, page: int | None = 1, section: str = "") -> ParsedBlock:
    return ParsedBlock(text=text, page=page, section_path=section)


class TestChunkBlocks:
    def test_short_block_is_single_chunk(self) -> None:
        drafts = chunk_blocks([_block("Short sentence.")], target_tokens=400)
        assert len(drafts) == 1
        assert drafts[0].content == "Short sentence."
        assert drafts[0].parent_text == "Short sentence."

    def test_long_block_splits_into_overlapping_windows(self) -> None:
        text = " ".join(f"Sentence number {i}." for i in range(200))
        drafts = chunk_blocks([_block(text)], target_tokens=50, overlap_tokens=10)
        assert len(drafts) > 1
        assert all(d.token_count <= 50 for d in drafts)
        assert all(d.parent_text == text for d in drafts)

    def test_children_do_not_cross_parents(self) -> None:
        long_text = " ".join(f"Word {i} here." for i in range(100))
        drafts = chunk_blocks(
            [_block(long_text, page=1), _block(long_text, page=2)],
            target_tokens=40,
            overlap_tokens=5,
        )
        pages = {d.parent_ordinal: d.page for d in drafts}
        assert pages == {0: 1, 1: 2}

    def test_ordinals_are_sequential(self) -> None:
        text = " ".join(f"Item {i}." for i in range(60))
        drafts = chunk_blocks([_block(text), _block(text)], target_tokens=30, overlap_tokens=5)
        assert [d.ordinal for d in drafts] == list(range(len(drafts)))

    def test_empty_and_whitespace_blocks_skipped(self) -> None:
        assert chunk_blocks([_block("   "), _block("")], target_tokens=100) == []

    def test_metadata_preserved(self) -> None:
        drafts = chunk_blocks(
            [_block("Text here.", page=7, section="Intro > Goals")], target_tokens=100
        )
        assert drafts[0].page == 7
        assert drafts[0].section_path == "Intro > Goals"

    def test_content_hash_deterministic(self) -> None:
        first = chunk_blocks([_block("Same text.")], target_tokens=100)[0]
        second = chunk_blocks([_block("Same text.")], target_tokens=100)[0]
        assert first.content_hash == second.content_hash
        assert len(first.content_hash) == 64

    def test_invalid_target(self) -> None:
        with pytest.raises(ValueError):
            chunk_blocks([_block("x")], target_tokens=0)

    def test_invalid_overlap(self) -> None:
        with pytest.raises(ValueError):
            chunk_blocks([_block("x")], target_tokens=10, overlap_tokens=10)

    def test_no_sentence_boundaries_still_chunks(self) -> None:
        text = " ".join(f"token{i}" for i in range(300))
        drafts = chunk_blocks([_block(text)], target_tokens=50, overlap_tokens=0)
        assert len(drafts) > 1

    def test_count_tokens(self) -> None:
        assert count_tokens("hello world") >= 2
