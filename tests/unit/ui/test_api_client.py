import httpx
import pytest
from ui.api_client import ApiError, DocuCiteClient


def _client(handler) -> DocuCiteClient:
    return DocuCiteClient(base_url="http://testserver", transport=httpx.MockTransport(handler))


async def _ok_response(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/health":
        return httpx.Response(200, json={"success": True, "data": {"status": "ok"}, "error": None})
    if request.url.path == "/v1/documents" and request.method == "GET":
        return httpx.Response(
            200,
            json={"success": True, "data": [{"document_id": "d1"}], "error": None},
        )
    if request.url.path == "/v1/query":
        body = request.read().decode()
        assert '"top_k":4' in body
        assert '"rerank":true' in body
        return httpx.Response(
            200, json={"success": True, "data": {"answer": "a", "citations": []}, "error": None}
        )
    if request.url.path == "/v1/documents" and request.method == "POST":
        assert b'name="title"' in request.read()
        return httpx.Response(
            200, json={"success": True, "data": {"chunk_count": 3}, "error": None}
        )
    if request.url.path == "/v1/eval/runs":
        return httpx.Response(200, json={"success": True, "data": {"run_id": "r1"}, "error": None})
    raise AssertionError(f"unexpected request {request.method} {request.url}")


class TestSuccessEnvelope:
    async def test_health(self) -> None:
        client = _client(_ok_response)
        assert await client.health() == {"status": "ok"}

    async def test_documents(self) -> None:
        client = _client(_ok_response)
        assert await client.documents() == [{"document_id": "d1"}]

    async def test_query_sends_options(self) -> None:
        client = _client(_ok_response)
        result = await client.query("Q?", top_k=4, use_hybrid=False, rerank=True)
        assert result == {"answer": "a", "citations": []}

    async def test_ingest_multipart(self) -> None:
        client = _client(_ok_response)
        result = await client.ingest("a.pdf", "application/pdf", b"%PDF", "Title")
        assert result == {"chunk_count": 3}

    async def test_run_eval(self) -> None:
        client = _client(_ok_response)
        assert await client.run_eval("data/eval.jsonl", ["baseline"]) == {"run_id": "r1"}


class TestErrorEnvelope:
    async def test_error_envelope_raises_api_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                502,
                json={
                    "success": False,
                    "data": {"code": "ProviderError", "message": "LLM down"},
                    "error": None,
                },
            )

        client = _client(handler)
        with pytest.raises(ApiError) as raised:
            await client.query("Q?")
        assert raised.value.code == "ProviderError"
        assert raised.value.message == "LLM down"

    async def test_non_json_raises_api_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="boom")

        client = _client(handler)
        with pytest.raises(ApiError, match="non-JSON"):
            await client.health()

    async def test_not_envelope_raises_api_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"status": "ok"})

        client = _client(handler)
        with pytest.raises(ApiError, match="not an envelope"):
            await client.health()

    async def test_connection_error_raises_api_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        client = _client(handler)
        with pytest.raises(ApiError) as raised:
            await client.health()
        assert raised.value.code == "ConnectionError"
        assert "http://testserver" in raised.value.message
