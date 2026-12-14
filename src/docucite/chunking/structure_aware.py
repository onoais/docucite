"""Structure-aware small-to-big chunking.

Each parsed block becomes a *parent* (kept whole for context) and is split into
overlapping *child* token windows (the retrieval unit). Children never cross a
parent boundary, so a hit can be expanded back to its parent text.
"""

import hashlib
import re
from dataclasses import dataclass

import tiktoken

from docucite.domain.entities import ParsedBlock

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True, slots=True)
class ChunkDraft:
    ordinal: int
    parent_ordinal: int
    section_path: str
    page: int | None
    content: str
    parent_text: str
    token_count: int
    content_hash: str


def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text))


def _split_sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_BOUNDARY.split(text) if part]


def _window(tokens: list[int], target: int, overlap: int) -> list[list[int]]:
    if target <= 0:
        raise ValueError("target tokens must be positive")
    if overlap < 0 or overlap >= target:
        raise ValueError("overlap must be in [0, target)")
    step = target - overlap
    return [
        tokens[start : start + target]
        for start in range(0, len(tokens), step)
        if start < len(tokens)
    ]


def chunk_blocks(
    blocks: tuple[ParsedBlock, ...] | list[ParsedBlock],
    *,
    target_tokens: int = 400,
    overlap_tokens: int = 50,
) -> list[ChunkDraft]:
    encoder = _encoder()
    if target_tokens <= 0:
        raise ValueError("target tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= target_tokens:
        raise ValueError("overlap must be in [0, target)")
    drafts: list[ChunkDraft] = []
    ordinal = 0
    for parent_ordinal, block in enumerate(blocks):
        if not block.text.strip():
            continue
        # Prefer sentence-aligned windows: tokenize sentence by sentence, then pack.
        sentences = _split_sentences(block.text) or [block.text]
        packed: list[list[int]] = []
        current: list[int] = []
        for sentence in sentences:
            encoded = encoder.encode(sentence)
            # A single oversized sentence is hard-split so a window never exceeds the target.
            pieces = [
                encoded[i : i + target_tokens] for i in range(0, len(encoded), target_tokens)
            ] or [encoded]
            for piece in pieces:
                if current and len(current) + len(piece) > target_tokens:
                    packed.append(current)
                    current = current[-overlap_tokens:] if overlap_tokens else []
                current.extend(piece)
        if current:
            packed.append(current)
        if not packed:
            packed = _window(encoder.encode(block.text), target_tokens, overlap_tokens)

        for window in packed:
            content = encoder.decode(window).strip()
            if not content:
                continue
            drafts.append(
                ChunkDraft(
                    ordinal=ordinal,
                    parent_ordinal=parent_ordinal,
                    section_path=block.section_path,
                    page=block.page,
                    content=content,
                    parent_text=block.text,
                    token_count=len(window),
                    content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                )
            )
            ordinal += 1
    return drafts
