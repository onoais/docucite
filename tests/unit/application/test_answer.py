import uuid

import pytest

from docucite.application.answer import (
    AnswerConfig,
    AnswerService,
    build_context,
    verify_claims,
)
from docucite.domain.entities import Chunk, RetrievedChunk
from docucite.domain.errors import LLMError

CHUNK_A = uuid.uuid4()
CHUNK_B = uuid.uuid4()


def _chunk(cid: uuid.UUID, content: str, page: int | None = 1, parent: str = "") -> Chunk:
    return Chunk(
        id=cid,
        document_version_id=uuid.uuid4(),
        ordinal=0,
        parent_ordinal=0,
        section_path="Intro",
        page=page,
        content=content,
        token_count=len(content.split()),
        content_hash="h",
        parent_text=parent,
    )


def _retrieved() -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=_chunk(CHUNK_A, "The refund window is 30 days from purchase."), score=0.9
        ),
        RetrievedChunk(chunk=_chunk(CHUNK_B, "Shipping takes 5 business days.", page=2), score=0.8),
    ]


class TestVerifyClaims:
    def test_valid_claim_with_verbatim_quote(self) -> None:
        raw = {
            "answer": "Refunds last 30 days.",
            "claims": [
                {
                    "text": "Refund window is 30 days",
                    "chunk_ids": [str(CHUNK_A)],
                    "quote": "The refund window is 30 days from purchase.",
                }
            ],
        }
        result = verify_claims(raw, _retrieved())
        assert len(result.claims) == 1
        assert result.claims[0].verified
        assert result.citations[0].chunk_id == CHUNK_A

    def test_quote_not_in_source_rejected(self) -> None:
        raw = {
            "claims": [
                {"text": "Refunds last a year", "chunk_ids": [str(CHUNK_A)], "quote": "one year"}
            ]
        }
        result = verify_claims(raw, _retrieved())
        assert result.claims == ()
        assert len(result.rejected_claims) == 1
        assert result.validity_ratio == 0.0

    def test_hallucinated_chunk_id_rejected(self) -> None:
        raw = {
            "claims": [
                {
                    "text": "X",
                    "chunk_ids": [str(uuid.uuid4())],
                    "quote": "The refund window is 30 days from purchase.",
                }
            ]
        }
        result = verify_claims(raw, _retrieved())
        assert len(result.rejected_claims) == 1

    def test_missing_quote_rejected(self) -> None:
        raw = {"claims": [{"text": "X", "chunk_ids": [str(CHUNK_A)]}]}
        result = verify_claims(raw, _retrieved())
        assert len(result.rejected_claims) == 1

    def test_whitespace_insensitive_quote_match(self) -> None:
        raw = {
            "claims": [
                {
                    "text": "X",
                    "chunk_ids": [str(CHUNK_A)],
                    "quote": "The  refund   window is 30 days",
                }
            ]
        }
        result = verify_claims(raw, _retrieved())
        assert len(result.claims) == 1

    def test_case_insensitive_quote_match(self) -> None:
        raw = {
            "claims": [
                {"text": "X", "chunk_ids": [str(CHUNK_A)], "quote": "THE REFUND WINDOW IS 30 DAYS"}
            ]
        }
        assert len(verify_claims(raw, _retrieved()).claims) == 1

    def test_malformed_id_ignored(self) -> None:
        raw = {"claims": [{"text": "X", "chunk_ids": ["not-a-uuid"], "quote": "q"}]}
        result = verify_claims(raw, _retrieved())
        assert len(result.rejected_claims) == 1

    def test_mixed_valid_and_invalid_ratio(self) -> None:
        raw = {
            "claims": [
                {
                    "text": "ok",
                    "chunk_ids": [str(CHUNK_B)],
                    "quote": "Shipping takes 5 business days.",
                },
                {"text": "bad", "chunk_ids": [str(CHUNK_B)], "quote": "made up"},
            ]
        }
        result = verify_claims(raw, _retrieved())
        assert result.validity_ratio == 0.5

    def test_empty_claims(self) -> None:
        assert verify_claims({}, _retrieved()).validity_ratio == 0.0


class TestBuildContext:
    def test_includes_chunk_ids_and_parent_text(self) -> None:
        context = build_context(
            [RetrievedChunk(_chunk(CHUNK_A, "child text", parent="parent text"), score=1.0)]
        )
        assert str(CHUNK_A) in context
        assert "parent text" in context
        assert "child text" not in context

    def test_falls_back_to_content_without_parent(self) -> None:
        context = build_context([RetrievedChunk(_chunk(CHUNK_A, "only content"), score=1.0)])
        assert "only content" in context

    def test_page_or_section_label(self) -> None:
        context = build_context([RetrievedChunk(_chunk(CHUNK_A, "x", page=None), score=1.0)])
        assert "Intro" in context


class _FakeLLM:
    def __init__(self, response: dict) -> None:
        self.response = response
        self.calls: list[tuple[str, str]] = []

    async def complete_json(self, *, system: str, user: str) -> dict:
        self.calls.append((system, user))
        return self.response


class TestAnswerService:
    async def test_answer_grounded(self) -> None:
        llm = _FakeLLM(
            {
                "answer": "30 days.",
                "claims": [
                    {
                        "text": "30 days",
                        "chunk_ids": [str(CHUNK_A)],
                        "quote": "The refund window is 30 days from purchase.",
                    }
                ],
            }
        )
        service = AnswerService(llm, AnswerConfig(abstain_min_score=0.1))
        answer = await service.answer("How long is the refund window?", _retrieved())
        assert not answer.abstained
        assert answer.text == "30 days."
        assert len(answer.citations) == 1
        assert "Question:" in llm.calls[0][1]

    async def test_abstain_when_no_context(self) -> None:
        service = AnswerService(_FakeLLM({}))
        answer = await service.answer("q", [])
        assert answer.abstained

    async def test_abstain_on_low_score(self) -> None:
        service = AnswerService(_FakeLLM({"answer": "x"}), AnswerConfig(abstain_min_score=0.95))
        answer = await service.answer("q", _retrieved())
        assert answer.abstained

    async def test_abstain_when_llm_returns_empty(self) -> None:
        service = AnswerService(
            _FakeLLM({"answer": "", "claims": []}), AnswerConfig(abstain_min_score=0.1)
        )
        answer = await service.answer("q", _retrieved())
        assert answer.abstained

    async def test_abstain_when_all_claims_rejected_and_no_text(self) -> None:
        llm = _FakeLLM({"answer": "", "claims": [{"text": "X", "chunk_ids": [], "quote": ""}]})
        service = AnswerService(llm, AnswerConfig(abstain_min_score=0.1))
        answer = await service.answer("q", _retrieved())
        assert answer.abstained

    async def test_non_dict_response_raises(self) -> None:
        class BadLLM:
            async def complete_json(self, *, system: str, user: str) -> dict:
                return ["not", "a", "dict"]  # type: ignore[return-value]

        service = AnswerService(BadLLM(), AnswerConfig(abstain_min_score=0.1))
        with pytest.raises(LLMError):
            await service.answer("q", _retrieved())
