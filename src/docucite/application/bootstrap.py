"""Composition root: builds concrete adapters from settings (no globals)."""

from dataclasses import dataclass
from typing import Any

import asyncpg
import redis.asyncio as aioredis

from docucite.adapters.llm.chat import OpenAICompatibleChat
from docucite.adapters.llm.embedding import OpenAICompatibleEmbedder, RedisEmbeddingCache
from docucite.adapters.parsing.docx_parser import DocxParser
from docucite.adapters.parsing.pdf_parser import PdfParser
from docucite.adapters.parsing.registry import ParserRegistry
from docucite.adapters.parsing.text_parser import TextParser
from docucite.adapters.persistence.postgres_repository import PostgresRepository
from docucite.application.answer import AnswerConfig, AnswerService
from docucite.application.evaluate import Evaluator
from docucite.application.ingest import IngestionService
from docucite.application.rerank import IdentityReranker, LLMReranker
from docucite.application.retrieve import HybridRetriever, RetrievalConfig
from docucite.config import Settings


@dataclass
class Dependencies:
    settings: Settings
    pool: Any
    redis: Any
    documents: PostgresRepository
    chunks: PostgresRepository
    embedder: OpenAICompatibleEmbedder
    retriever: HybridRetriever
    answerer: AnswerService
    ingestion: IngestionService
    reranker: Any
    evaluator: Evaluator

    async def close(self) -> None:  # pragma: no cover - IO
        await self.pool.close()
        await self.redis.aclose()


async def build_dependencies(settings: Settings) -> Dependencies:  # pragma: no cover - IO wiring
    pool = await asyncpg.create_pool(dsn=settings.database_url, min_size=1, max_size=5)
    redis_client = aioredis.from_url(settings.redis_url)
    embedder = OpenAICompatibleEmbedder(settings, cache=RedisEmbeddingCache(redis_client))
    chat = OpenAICompatibleChat(settings)
    repository = PostgresRepository(pool)
    registry = ParserRegistry([PdfParser(), DocxParser(), TextParser()])
    retriever = HybridRetriever(
        repository,
        embedder,
        RetrievalConfig(
            top_k=settings.retrieval_top_k,
            candidates=settings.retrieval_candidates,
            rrf_k=settings.rrf_k,
        ),
    )
    answerer = AnswerService(chat, AnswerConfig(abstain_min_score=settings.abstain_min_score))
    ingestion = IngestionService(
        registry,
        embedder,
        repository,
        repository,
        target_tokens=settings.chunk_target_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    reranker = LLMReranker(chat) if settings.enable_llm_rerank else IdentityReranker()
    evaluator = Evaluator(retriever=retriever, answerer=answerer, reranker=reranker)
    return Dependencies(
        settings=settings,
        pool=pool,
        redis=redis_client,
        documents=repository,
        chunks=repository,
        embedder=embedder,
        retriever=retriever,
        answerer=answerer,
        ingestion=ingestion,
        reranker=reranker,
        evaluator=evaluator,
    )
