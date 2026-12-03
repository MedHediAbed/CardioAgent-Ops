import json

import httpx
import pytest

import config
from agents.schemas import AnalystOutput, CardiologistOutput
from clients.llm_client import LLMError, _inline_refs, chat_structured

ANALYST = {"summary": "Souffle anormal probable.", "severity": "high", "key_findings": ["Classe anormale"]}


def use_provider(monkeypatch, provider, key="test-key", model="test-model"):
    monkeypatch.setattr(config, "LLM_PROVIDER", provider)
    monkeypatch.setattr(config, "LLM_API_KEY", key)
    monkeypatch.setattr(config, "LLM_MODEL", model)


def fake_client(handler):
    return httpx.Client(base_url="http://llm.test", transport=httpx.MockTransport(handler))


def test_anthropic_forced_tool_call(monkeypatch):
    use_provider(monkeypatch, "anthropic")
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["headers"] = request.headers
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"content": [
            {"type": "tool_use", "id": "t1", "name": "answer", "input": ANALYST}
        ]})

    result = chat_structured("sys", "user", AnalystOutput, client=fake_client(handler))

    assert result.severity == "high"
    assert seen["path"] == "/v1/messages"
    assert seen["headers"]["x-api-key"] == "test-key"
    assert seen["body"]["tool_choice"] == {"type": "tool", "name": "answer"}
    assert seen["body"]["system"] == "sys"


def test_openai_json_mode(monkeypatch):
    use_provider(monkeypatch, "openai")
    seen = {}

    def handler(request):
        seen["path"] = request.url.path
        seen["auth"] = request.headers["authorization"]
        content = "```json\n" + json.dumps(ANALYST) + "\n```"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    result = chat_structured("sys", "user", AnalystOutput, client=fake_client(handler))

    assert result.summary == ANALYST["summary"]
    assert seen["path"] == "/chat/completions"
    assert seen["auth"] == "Bearer test-key"


def test_ollama_unchanged(monkeypatch):
    use_provider(monkeypatch, "ollama", key="")

    def handler(request):
        assert request.url.path == "/api/chat"
        return httpx.Response(200, json={"message": {"content": json.dumps(ANALYST)}})

    assert chat_structured("sys", "user", AnalystOutput, client=fake_client(handler)).severity == "high"


def test_missing_api_key(monkeypatch):
    use_provider(monkeypatch, "anthropic", key="")
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        chat_structured("sys", "user", AnalystOutput, client=fake_client(lambda r: httpx.Response(500)))


def test_rejected_key_not_retried(monkeypatch):
    use_provider(monkeypatch, "anthropic")
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, json={"error": {"message": "invalid x-api-key"}})

    with pytest.raises(LLMError, match="401"):
        chat_structured("sys", "user", AnalystOutput, client=fake_client(handler))
    assert len(calls) == 1


def test_invalid_output_retried_then_error(monkeypatch):
    use_provider(monkeypatch, "openai")
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"severity\": \"extreme\"}"}}]})

    with pytest.raises(LLMError):
        chat_structured("sys", "user", AnalystOutput, max_retries=2, client=fake_client(handler))
    assert len(calls) == 3


def test_schema_refs_inlined():
    schema = _inline_refs(CardiologistOutput.model_json_schema())
    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
    assert schema["properties"]["citations"]["items"]["properties"]["source"]["type"] == "string"


def test_rate_limit_waits_then_succeeds(monkeypatch):
    use_provider(monkeypatch, "openai")
    monkeypatch.setattr(config, "LLM_REASONING_EFFORT", "low")
    waits, bodies = [], []
    monkeypatch.setattr("clients.llm_client.time.sleep", waits.append)

    def handler(request):
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:
            return httpx.Response(429, headers={"retry-after": "7"}, json={"error": {"message": "rate limit"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(ANALYST)}}]})

    result = chat_structured("sys", "user", AnalystOutput, client=fake_client(handler))

    assert result.severity == "high"
    assert waits == [7.0]
    assert bodies[0]["reasoning_effort"] == "low"
