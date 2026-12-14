"""HTTP client for the DocuCite REST API, used by the Streamlit demo UI."""

import asyncio
import os
from dataclasses import dataclass, field
from typing import Any

import httpx


class ApiError(Exception):
    """A failed API call: transport error or an error envelope from the server."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _default_base_url() -> str:
    return os.environ.get("DOCUCITE_API_URL", "http://localhost:8000").rstrip("/")


@dataclass(frozen=True)
class DocuCiteClient:
    base_url: str = field(default_factory=_default_base_url)
    timeout: float = 60.0
    transport: httpx.AsyncBaseTransport | None = field(default=None, repr=False, compare=False)

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            async with httpx.AsyncClient(
                base_url=self.base_url, timeout=self.timeout, transport=self.transport
            ) as client:
                response = await client.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiError(
                "ConnectionError", f"Cannot reach the API at {self.base_url}: {exc}"
            ) from exc

        try:
            envelope = response.json()
        except ValueError as exc:
            raise ApiError("InvalidResponse", "API returned a non-JSON response") from exc
        if not isinstance(envelope, dict) or "success" not in envelope:
            raise ApiError("InvalidResponse", "API response is not an envelope")
        if not envelope["success"]:
            error = envelope.get("data") or {}
            raise ApiError(
                str(error.get("code", "Error")),
                str(error.get("message", response.text)),
            )
        return envelope.get("data")

    async def health(self) -> dict:
        return await self._request("GET", "/health")

    async def ingest(self, filename: str, mime: str, data: bytes, title: str) -> dict:
        return await self._request(
            "POST",
            "/v1/documents",
            files={"file": (filename, data, mime)},
            data={"title": title},
        )

    async def documents(self) -> list[dict]:
        return await self._request("GET", "/v1/documents")

    async def query(
        self,
        question: str,
        *,
        top_k: int = 8,
        use_hybrid: bool = True,
        rerank: bool = False,
        filters: dict[str, str] | None = None,
    ) -> dict:
        return await self._request(
            "POST",
            "/v1/query",
            json={
                "question": question,
                "top_k": top_k,
                "use_hybrid": use_hybrid,
                "rerank": rerank,
                "filters": filters,
            },
        )

    async def run_eval(self, dataset_path: str, configs: list[str]) -> dict:
        return await self._request(
            "POST", "/v1/eval/runs", json={"dataset_path": dataset_path, "configs": configs}
        )


def run(coroutine):
    """Run a coroutine from Streamlit's synchronous script context."""
    return asyncio.run(coroutine)
