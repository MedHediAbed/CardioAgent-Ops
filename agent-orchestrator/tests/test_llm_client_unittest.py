"""Provider contract checks that do not call external LLM services."""
import json
import unittest
from unittest.mock import patch

import httpx
import config
from agents.schemas import AnalystOutput
from clients.llm_client import LLMError, chat_structured


ANALYST = {"summary": "Souffle anormal probable.", "severity": "high", "key_findings": ["Classe anormale"]}


class LLMProviderTests(unittest.TestCase):
    def test_all_provider_request_formats(self):
        for provider in ("ollama", "anthropic", "openai"):
            with self.subTest(provider=provider):
                def handle(request):
                    body = json.loads(request.content)
                    if provider == "ollama":
                        self.assertEqual(request.url.path, "/api/chat")
                        return httpx.Response(200, json={"message": {"content": json.dumps(ANALYST)}})
                    if provider == "anthropic":
                        self.assertEqual(request.url.path, "/v1/messages")
                        self.assertEqual(body["tool_choice"]["name"], "answer")
                        return httpx.Response(200, json={"content": [{"type": "tool_use", "input": ANALYST}]})
                    self.assertEqual(request.url.path, "/chat/completions")
                    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(ANALYST)}}]})

                with patch.multiple(config, LLM_PROVIDER=provider, LLM_API_KEY="test-key", LLM_MODEL="test-model"):
                    with httpx.Client(base_url="http://llm.test", transport=httpx.MockTransport(handle)) as client:
                        result = chat_structured("system", "user", AnalystOutput, client=client)
                self.assertEqual(result.severity, "high")

    def test_missing_key_and_malformed_response_fail_safely(self):
        with patch.multiple(config, LLM_PROVIDER="openai", LLM_API_KEY="", LLM_MODEL="test-model"):
            with self.assertRaises(LLMError):
                chat_structured("system", "user", AnalystOutput)
        with patch.multiple(config, LLM_PROVIDER="openai", LLM_API_KEY="test-key", LLM_MODEL="test-model"):
            with httpx.Client(base_url="http://llm.test", transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": []}))) as client:
                with self.assertRaises(LLMError):
                    chat_structured("system", "user", AnalystOutput, max_retries=0, client=client)


if __name__ == "__main__":
    unittest.main()
