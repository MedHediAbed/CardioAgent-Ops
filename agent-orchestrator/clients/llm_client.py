from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

import config

T = TypeVar("T", bound=BaseModel)


class LLMError(Exception):
    """Levée quand le LLM est injoignable ou renvoie une sortie invalide."""


def chat_structured(
    system: str,
    user: str,
    schema: type[T],
    max_retries: int = 2,
    client: httpx.Client | None = None,
) -> T:
    """Interroge Ollama et renvoie un objet Pydantic validé."""
    payload = {
        "model": config.LLM_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "format": schema.model_json_schema(),
        "options": {"temperature": 0.1},
    }

    owns_client = client is None
    http = client or httpx.Client(
        base_url=config.LLM_BASE_URL, timeout=config.LLM_TIMEOUT_S
    )
    last_error: Exception | None = None
    try:
        for _ in range(max_retries + 1):
            try:
                response = http.post("/api/chat", json=payload)
                response.raise_for_status()
                content = response.json()["message"]["content"]
                return schema.model_validate_json(content)
            except (httpx.HTTPError, KeyError, ValidationError) as exc:
                last_error = exc
        raise LLMError(
            f"Échec après {max_retries + 1} tentative(s) : {last_error}"
        ) from last_error
    finally:
        if owns_client:
            http.close()