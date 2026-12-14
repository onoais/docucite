import json

import httpx
import pytest

from docucite.adapters.llm.chat import OpenAICompatibleChat
from docucite.config import Settings
from docucite.domain.errors import LLMError


def _settings() -> Settings:
    return Settings(chat_base_url="https://llm.test/v1", chat_api_key="k", chat_model="m")


def _client(content: str, status: int = 200) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"choices": [{"message": {"content": content}}]})

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


class TestChat:
    async def test_parses_json_content(self) -> None:
        client = _client(json.dumps({"answer": "ok"}))
        chat = OpenAICompatibleChat(_settings(), client=client)
        assert await chat.complete_json(system="s", user="u") == {"answer": "ok"}

    async def test_http_error(self) -> None:
        chat = OpenAICompatibleChat(_settings(), client=_client("{}", status=500))
        with pytest.raises(LLMError):
            await chat.complete_json(system="s", user="u")

    async def test_invalid_json_content(self) -> None:
        chat = OpenAICompatibleChat(_settings(), client=_client("not json"))
        with pytest.raises(LLMError):
            await chat.complete_json(system="s", user="u")

    async def test_non_object_json(self) -> None:
        chat = OpenAICompatibleChat(_settings(), client=_client("[1, 2]"))
        with pytest.raises(LLMError):
            await chat.complete_json(system="s", user="u")

    async def test_missing_choices(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"unexpected": True})

        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        with pytest.raises(LLMError):
            await OpenAICompatibleChat(_settings(), client=client).complete_json(
                system="s", user="u"
            )
