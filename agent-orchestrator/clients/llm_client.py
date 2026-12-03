import json
import re
import time
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

import config

T = TypeVar("T", bound=BaseModel)

ANTHROPIC_VERSION = "2023-06-01"


class LLMError(Exception):
    """Levée quand le LLM est injoignable ou renvoie une sortie invalide."""


def _inline_refs(schema: dict) -> dict:
    """Schéma JSON sans $ref / $defs (certaines API ne les résolvent pas)."""
    definitions = schema.get("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(definitions[node["$ref"].split("/")[-1]])
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


def _extract_json(text: str) -> str:
    """Le JSON d'une réponse texte, même entouré de ```json ... ```."""
    match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if match:
        return match.group(1)
    start, end = text.find("{"), text.rfind("}")
    return text[start:end + 1] if start != -1 and end > start else text


# ---------- un appel par fournisseur : renvoie le JSON (str) produit par le LLM ----------

def _call_ollama(http: httpx.Client, system: str, user: str, schema: type[BaseModel]) -> str:
    response = http.post("/api/chat", json={
        "model": config.LLM_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "format": schema.model_json_schema(),
        "options": {"temperature": 0.1},
    })
    response.raise_for_status()
    return response.json()["message"]["content"]


def _call_anthropic(http: httpx.Client, system: str, user: str, schema: type[BaseModel]) -> str:
    # Sortie structurée : un outil dont le schéma d'entrée est le schéma Pydantic,
    # et dont l'appel est imposé (tool_choice)
    response = http.post("/v1/messages", headers={
        "x-api-key": config.LLM_API_KEY,
        "anthropic-version": ANTHROPIC_VERSION,
    }, json={
        "model": config.LLM_MODEL,
        "max_tokens": config.LLM_MAX_TOKENS,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "tools": [{
            "name": "answer",
            "description": f"Réponse structurée ({schema.__name__}).",
            "input_schema": _inline_refs(schema.model_json_schema()),
        }],
        "tool_choice": {"type": "tool", "name": "answer"},
    })
    response.raise_for_status()
    blocks = response.json()["content"]
    tool_input = next(block["input"] for block in blocks if block["type"] == "tool_use")
    return json.dumps(tool_input)


def _call_openai(http: httpx.Client, system: str, user: str, schema: type[BaseModel]) -> str:
    # Mode JSON (le plus largement supporté par les API compatibles OpenAI) +
    # schéma attendu dans le message système
    schema_text = json.dumps(_inline_refs(schema.model_json_schema()), ensure_ascii=False)
    body = {
        "model": config.LLM_MODEL,
        "max_tokens": config.LLM_MAX_TOKENS,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": f"{system}\n\nRéponds uniquement par un objet JSON "
                                          f"conforme à ce schéma :\n{schema_text}"},
            {"role": "user", "content": user},
        ],
    }
    if config.LLM_REASONING_EFFORT:
        body["reasoning_effort"] = config.LLM_REASONING_EFFORT
    response = http.post("/chat/completions", headers={
        "Authorization": f"Bearer {config.LLM_API_KEY}",
    }, json=body)
    response.raise_for_status()
    return _extract_json(response.json()["choices"][0]["message"]["content"])


def _retry_after(response: httpx.Response) -> float:
    """Secondes à attendre avant de réessayer (en-tête retry-after), 0 si ce n'est pas une limite de débit."""
    if response.status_code not in (429, 503, 529):
        return 0.0
    try:
        wait = float(response.headers.get("retry-after", "5"))
    except ValueError:
        wait = 5.0
    return min(max(wait, 1.0), config.LLM_RATE_LIMIT_WAIT_S)


_PROVIDERS = {"ollama": _call_ollama, "anthropic": _call_anthropic, "openai": _call_openai}


def check_config():
    """Erreur explicite si le fournisseur choisi est mal configuré."""
    if config.LLM_PROVIDER != "ollama" and not config.LLM_API_KEY:
        raise LLMError(f"LLM_PROVIDER={config.LLM_PROVIDER} : LLM_API_KEY manquante")
    if not config.LLM_MODEL:
        raise LLMError(f"LLM_PROVIDER={config.LLM_PROVIDER} : LLM_MODEL manquant")


def chat_structured(
    system: str,
    user: str,
    schema: type[T],
    max_retries: int = 2,
    client: httpx.Client | None = None,
) -> T:
    """Interroge le LLM configuré (LLM_PROVIDER) et renvoie un objet Pydantic validé."""
    check_config()
    call = _PROVIDERS[config.LLM_PROVIDER]

    owns_client = client is None
    http = client or httpx.Client(
        base_url=config.LLM_BASE_URL, timeout=config.LLM_TIMEOUT_S
    )
    last_error: Exception | None = None
    try:
        for _ in range(max_retries + 1):
            try:
                content = call(http, system, user, schema)
                return schema.model_validate_json(content)
            except httpx.HTTPStatusError as exc:
                # Clé refusée / requête invalide : inutile de réessayer
                if exc.response.status_code in (400, 401, 403, 404):
                    raise LLMError(
                        f"{config.LLM_PROVIDER} a refusé la requête "
                        f"({exc.response.status_code}) : {exc.response.text[:300]}"
                    ) from exc
                last_error = exc
                # Limite de débit (429) / surcharge : attendre ce que l'API demande
                wait = _retry_after(exc.response)
                if wait:
                    time.sleep(wait)
            except (httpx.HTTPError, KeyError, StopIteration, ValidationError) as exc:
                last_error = exc
        raise LLMError(
            f"Échec après {max_retries + 1} tentative(s) : {last_error}"
        ) from last_error
    finally:
        if owns_client:
            http.close()
