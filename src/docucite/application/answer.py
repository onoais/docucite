"""Answer generation with structured claims, code-side citation verification and abstention."""

import re
import uuid
from dataclasses import dataclass

from docucite.domain.entities import Answer, Citation, Claim, RetrievedChunk
from docucite.domain.errors import LLMError
from docucite.ports.repositories import LLMClient

SYSTEM_PROMPT = """You answer questions strictly from the provided context.
Return JSON only, with this shape:
{"answer": "<text or empty string if context is insufficient>",
 "claims": [{"text": "<one factual statement>",
             "chunk_ids": ["<id>", ...],
             "quote": "<verbatim span from the cited chunk>"}]}
Every claim must cite at least one chunk id from the context and include a verbatim quote.
If the context does not contain the answer, return {"answer": "", "claims": []}.
Never use outside knowledge."""

_WHITESPACE = re.compile(r"\s+")


def _collapse(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip().lower()


@dataclass(frozen=True, slots=True)
class VerificationResult:
    claims: tuple[Claim, ...]
    rejected_claims: tuple[Claim, ...]
    citations: tuple[Citation, ...]

    @property
    def validity_ratio(self) -> float:
        total = len(self.claims) + len(self.rejected_claims)
        return len(self.claims) / total if total else 0.0


def _parse_claims(raw: dict) -> list[tuple[Claim, str]]:
    parsed: list[tuple[Claim, str]] = []
    for item in raw.get("claims", []) or []:
        text = str(item.get("text", "")).strip()
        quote = str(item.get("quote", ""))
        chunk_ids: list[uuid.UUID] = []
        for raw_id in item.get("chunk_ids", []) or []:
            try:
                chunk_ids.append(uuid.UUID(str(raw_id)))
            except ValueError:
                continue  # hallucinated / malformed id
        if text:
            parsed.append((Claim(text=text, chunk_ids=tuple(chunk_ids)), quote))
    return parsed


def verify_claims(raw: dict, retrieved: list[RetrievedChunk]) -> VerificationResult:
    """Trust nothing from the LLM: ids must be retrieved and quotes must be verbatim."""
    by_id = {item.chunk.id: item.chunk for item in retrieved}
    accepted: list[Claim] = []
    rejected: list[Claim] = []
    citations: dict[uuid.UUID, Citation] = {}
    for claim, quote in _parse_claims(raw):
        valid_ids = [cid for cid in claim.chunk_ids if cid in by_id]
        quote_ok = bool(quote.strip()) and any(
            _collapse(quote) in _collapse(by_id[cid].content) for cid in valid_ids
        )
        if valid_ids and quote_ok:
            accepted.append(Claim(text=claim.text, chunk_ids=tuple(valid_ids), verified=True))
            for cid in valid_ids:
                chunk = by_id[cid]
                citations.setdefault(
                    cid,
                    Citation(
                        chunk_id=cid,
                        document_title=chunk.document_title,
                        page=chunk.page,
                        snippet=chunk.content[:280],
                    ),
                )
        else:
            rejected.append(claim)
    return VerificationResult(
        claims=tuple(accepted), rejected_claims=tuple(rejected), citations=tuple(citations.values())
    )


def build_context(retrieved: list[RetrievedChunk]) -> str:
    parts = []
    for item in retrieved:
        chunk = item.chunk
        location = f"page {chunk.page}" if chunk.page else chunk.section_path or "section"
        parts.append(f"[chunk_id={chunk.id}] ({location})\n{chunk.parent_text or chunk.content}")
    return "\n\n---\n\n".join(parts)


@dataclass(frozen=True, slots=True)
class AnswerConfig:
    top_k: int = 8
    abstain_min_score: float = 0.25


class AnswerService:
    def __init__(self, llm: LLMClient, config: AnswerConfig | None = None) -> None:
        self._llm = llm
        self._config = config or AnswerConfig()

    async def answer(self, question: str, retrieved: list[RetrievedChunk]) -> Answer:
        if not retrieved:
            return self._abstain()
        best = max(item.score for item in retrieved)
        if best < self._config.abstain_min_score:
            return self._abstain()

        raw = await self._llm.complete_json(
            system=SYSTEM_PROMPT,
            user=f"Question: {question}\n\nContext:\n{build_context(retrieved)}",
        )
        if not isinstance(raw, dict):
            raise LLMError("LLM did not return a JSON object")
        text = str(raw.get("answer", "")).strip()
        verified = verify_claims(raw, retrieved)
        if not text and not verified.claims:
            return self._abstain()
        return Answer(
            text=text,
            claims=verified.claims,
            citations=verified.citations,
            abstained=False,
        )

    @staticmethod
    def _abstain() -> Answer:
        return Answer(
            text="The provided documents do not contain enough information to answer.",
            claims=(),
            citations=(),
            abstained=True,
        )
