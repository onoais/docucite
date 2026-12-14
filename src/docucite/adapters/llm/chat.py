import json
from dataclasses import dataclass

import httpx

from docucite.config import Settings
from docucite.domain.errors import LLMError


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str


class OpenAICompatibleChat:
    def __init__(self, settings: Settings, *, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._client = client or httpx.AsyncClient(timeout=120)

    async def complete_json(self, *, system: str, user: str) -> dict:
        payload = {
            "model": self._settings.chat_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0,
        }
        try:
            response = await self._client.post(
                f"{self._settings.chat_base_url.rstrip('/')}/chat/completions",
                json=payload,
                headers={"Authorization": f"Bearer {self._settings.chat_api_key}"},
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LLMError(f"chat request failed: {exc}") from exc

        try:
            content = response.json()["choices"][0]["message"]["content"]
            parsed = json.loads(content)
        except (KeyError, IndexError, json.JSONDecodeError) as exc:
            raise LLMError(f"chat response was not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise LLMError("chat response JSON must be an object")
        return parsed
