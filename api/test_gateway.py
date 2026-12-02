import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch
import wave

from fastapi.testclient import TestClient
import httpx


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gateway = load_module("gateway", ROOT / "api" / "main.py")
AUDIO_RESULT = {
    "status": "success",
    "filename": "heart.wav",
    "sample_rate": 2000,
    "signal_length": 10000,
    "mfcc_shape": [13, 20],
    "prediction": None
}


def make_wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(2000)
        audio.writeframes(b"\x00\x00" * 10000)
    return buffer.getvalue()


class GatewayTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.handler = lambda request: httpx.Response(200, json=AUDIO_RESULT)

        def handle(request):
            self.requests.append(request)
            return self.handler(request)

        async def service_client():
            async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
                yield client

        gateway.app.dependency_overrides[gateway.get_service_client] = service_client
        self.addCleanup(gateway.app.dependency_overrides.clear)
        self.client = TestClient(gateway.app)
        self.addCleanup(self.client.close)
        for name, value in (
            ("AUDIO_ENGINE_URL", "http://audio-engine:8000"),
            ("RAG_ENGINE_URL", "http://rag-engine:8000")
        ):
            url_patch = patch.object(gateway, name, value)
            url_patch.start()
            self.addCleanup(url_patch.stop)

    def upload(self, data=None, filename="heart.wav", content=None):
        return self.client.post(
            "/analyze_pcg",
            files={"file": (filename, make_wav() if content is None else content, "audio/wav")},
            data=data or {}
        )

    def test_audio_only_forwards_original_file_and_returns_analysis(self):
        response = self.upload()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["audio_engine"], AUDIO_RESULT)
        self.assertIsNone(response.json()["rag"])
        self.assertEqual(response.json()["size_bytes"], len(make_wav()))
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(str(request.url), "http://audio-engine:8000/analyze")
        self.assertIn(b'filename="heart.wav"', request.content)
        self.assertIn(b"Content-Type: audio/wav", request.content)
        self.assertIn(make_wav(), request.content)

    def test_patient_requests_registry_prediction_and_orchestrator_report(self):
        prediction = {"label": "abnormal", "probability_abnormal": 0.87,
                      "model_name": "heart-sound-classifier", "version": "3"}
        report = {"audit": {"verdict": "needs_review"}}

        def handle(request):
            if request.url.path == "/analyze":
                return httpx.Response(200, json=AUDIO_RESULT)
            if request.url.path == "/registry/predict":
                self.assertIn(make_wav(), request.content)
                return httpx.Response(200, json=prediction)
            self.assertEqual(request.url.path, "/report")
            self.assertEqual(json.loads(request.content),
                             {"prediction": prediction, "patient": "adult with dyspnea"})
            return httpx.Response(200, json=report)

        self.handler = handle
        response = self.upload(data={"patient": "adult with dyspnea"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["prediction"], prediction)
        self.assertEqual(response.json()["report"], report)
        self.assertEqual([r.url.path for r in self.requests],
                         ["/analyze", "/registry/predict", "/report"])

    def test_registry_failure_stops_report(self):
        self.handler = lambda request: httpx.Response(
            200, json=AUDIO_RESULT) if request.url.path == "/analyze" else httpx.Response(503)
        response = self.upload(data={"patient": "adult"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual([r.url.path for r in self.requests], ["/analyze", "/registry/predict"])

    def test_frontend_prediction_without_report_even_with_patient(self):
        prediction = {"label": "normal", "probability_abnormal": 0.2, "duration_s": 11.0}
        self.handler = lambda request: httpx.Response(
            200, json=AUDIO_RESULT if request.url.path == "/analyze" else prediction)
        response = self.upload(data={"patient": "adult", "with_report": "false"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["prediction"], prediction)
        self.assertEqual(response.json()["duration_s"], 11.0)
        self.assertEqual([r.url.path for r in self.requests], ["/analyze", "/registry/predict"])

    def test_frontend_report_with_empty_patient_and_partial_failure(self):
        prediction = {"label": "abnormal", "probability_abnormal": 0.8}
        def handle(request):
            if request.url.path == "/analyze":
                return httpx.Response(200, json=AUDIO_RESULT)
            if request.url.path == "/registry/predict":
                return httpx.Response(200, json=prediction)
            self.assertEqual(json.loads(request.content), {"prediction": prediction, "patient": ""})
            return httpx.Response(503)
        self.handler = handle
        response = self.upload(data={"patient": "", "with_report": "true"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "partial")
        self.assertEqual(response.json()["prediction"], prediction)
        self.assertIn("agent-orchestrator", response.json()["report_error"])

    def test_status_reports_registry_readiness_and_orchestrator_liveness(self):
        def handle(request):
            if request.url.path == "/registry/ready":
                return httpx.Response(503, json={"detail": "model unavailable"})
            return httpx.Response(200, json={"status": "ok"})
        self.handler = handle
        response = self.client.get("/status")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["audio_engine"]["ok"])
        self.assertTrue(response.json()["agent_orchestrator"]["ok"])

    def test_audio_and_rag_return_both_results(self):
        rag_result = {"query": "systolic murmur", "results": [
            {"text": "Guideline passage", "source": "esc.pdf", "page": 12, "score": 0.8}
        ]}

        def handle(request):
            if request.url.path == "/analyze":
                return httpx.Response(200, json=AUDIO_RESULT)
            self.assertEqual(str(request.url), "http://rag-engine:8000/search")
            self.assertEqual(json.loads(request.content), {"query": "systolic murmur", "top_k": 3})
            return httpx.Response(200, json=rag_result)

        self.handler = handle
        response = self.upload(data={"query": "  systolic murmur  ", "top_k": "3"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["audio_engine"], AUDIO_RESULT)
        self.assertEqual(response.json()["rag"], rag_result)
        self.assertEqual([request.url.path for request in self.requests], ["/analyze", "/search"])

    def test_empty_retrieval_is_a_valid_result(self):
        def handle(request):
            return httpx.Response(200, json=AUDIO_RESULT if request.url.path == "/analyze"
                                  else {"query": "murmur", "results": []})

        self.handler = handle
        response = self.upload(data={"query": "murmur"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["rag"]["results"], [])

    def test_invalid_uploads_are_rejected_before_calling_services(self):
        for filename, content in (("heart.mp3", b"audio"), ("heart.wav", b"")):
            with self.subTest(filename=filename, content=content):
                self.assertEqual(self.upload(filename=filename, content=content).status_code, 400)
        self.assertEqual(self.requests, [])

    def test_missing_upload_is_rejected(self):
        self.assertEqual(self.client.post("/analyze_pcg").status_code, 422)
        self.assertEqual(self.requests, [])

    def test_oversized_and_disguised_uploads(self):
        with patch.object(gateway, "MAX_UPLOAD_BYTES", 10):
            self.assertEqual(self.upload().status_code, 413)
        self.assertEqual(self.upload(content=b"not a WAV").status_code, 400)
        self.assertEqual(self.requests, [])

    def test_incomplete_audio_success_is_rejected(self):
        for body in ({"status": "success"}, {**AUDIO_RESULT, "sample_rate": 8000},
                     {**AUDIO_RESULT, "prediction": "invented"}):
            self.handler = lambda request: httpx.Response(200, json=body)
            self.assertEqual(self.upload().status_code, 502)

    def test_docs_and_health_without_service_dependencies(self):
        for path in ("/health", "/docs", "/openapi.json"):
            self.assertEqual(self.client.get(path).status_code, 200)
        schema = self.client.get("/openapi.json").json()
        self.assertIn("GatewayResponse", schema["components"]["schemas"])

    def test_default_client_does_not_use_workstation_proxy(self):
        gateway.app.dependency_overrides.clear()
        with patch.dict(os.environ, {"ALL_PROXY": "socks5://127.0.0.1:1", "SERVICE_TRUST_ENV": "false"}):
            self.assertEqual(self.client.post("/analyze_pcg").status_code, 422)

    def test_blank_question_is_rejected_before_calling_services(self):
        self.assertEqual(self.upload(data={"query": "   "}).status_code, 400)
        self.assertEqual(self.requests, [])

    def test_invalid_top_k_is_rejected_before_calling_services(self):
        for top_k in ("0", "21", "invalid"):
            with self.subTest(top_k=top_k):
                self.assertEqual(self.upload(data={"query": "murmur", "top_k": top_k}).status_code, 422)
        self.assertEqual(self.requests, [])

    def test_unavailable_services_return_503_and_timeouts_return_504(self):
        for failed_path, service in (("/analyze", "audio-engine"), ("/search", "rag-engine")):
            for error_type, status in ((httpx.ConnectError, 503), (httpx.ReadTimeout, 504)):
                with self.subTest(service=service, error=error_type.__name__):
                    def handle(request):
                        if request.url.path == failed_path:
                            raise error_type("connection failed", request=request)
                        return httpx.Response(200, json=AUDIO_RESULT)

                    self.handler = handle
                    response = self.upload(data={"query": "murmur"})
                    self.assertEqual(response.status_code, status)
                    self.assertIn(service, response.json()["detail"])

    def test_upstream_http_errors_return_502(self):
        for failed_path in ("/analyze", "/search"):
            with self.subTest(failed_path=failed_path):
                def handle(request):
                    return (httpx.Response(500, json={"detail": "internal error"})
                            if request.url.path == failed_path
                            else httpx.Response(200, json=AUDIO_RESULT))

                self.handler = handle
                self.assertEqual(self.upload(data={"query": "murmur"}).status_code, 502)

    def test_invalid_upstream_responses_return_502(self):
        for failed_path in ("/analyze", "/search"):
            for bad_response in (httpx.Response(200, text="not JSON"),
                                 httpx.Response(200, json=[]),
                                 httpx.Response(200, json={})):
                with self.subTest(failed_path=failed_path, body=bad_response.content):
                    def handle(request):
                        return (bad_response if request.url.path == failed_path
                                else httpx.Response(200, json=AUDIO_RESULT))

                    self.handler = handle
                    self.assertEqual(self.upload(data={"query": "murmur"}).status_code, 502)


class ServiceRouter(httpx.AsyncBaseTransport):
    def __init__(self, audio_app, rag_app):
        self.transports = {
            "audio-engine": httpx.ASGITransport(app=audio_app),
            "rag-engine": httpx.ASGITransport(app=rag_app)
        }

    async def handle_async_request(self, request):
        return await self.transports[request.url.host].handle_async_request(request)

    async def aclose(self):
        for transport in self.transports.values():
            await transport.aclose()


class AudioRagIntegrationTests(unittest.TestCase):
    def test_real_audio_and_rag_routes_through_gateway(self):
        # Run the actual audio processing and both HTTP routes. Only the RAG
        # processing boundary is replaced, avoiding a model download and Qdrant.
        with patch.object(sys, "path", [str(ROOT / "audio-engine"), *sys.path]):
            audio = load_module("audio_service", ROOT / "audio-engine" / "main.py")

        passage = {"text": "ESC passage", "source": "esc.pdf", "page": 2, "score": 0.9}
        processing = types.ModuleType("rag_processing")
        processing.COLLECTION_NAME = "esc_guidelines"
        processing.EMBEDDING_MODEL = "test-model"
        processing.TOP_K = 4
        processing.count_chunks = Mock(return_value=1)
        processing.index_documents = Mock(return_value=[])
        processing.search = Mock(return_value=[passage])
        with patch.dict(sys.modules, {"rag_processing": processing}):
            rag = load_module("rag_service", ROOT / "rag-engine" / "main.py")

        async def service_client():
            async with httpx.AsyncClient(transport=ServiceRouter(audio.app, rag.app)) as client:
                yield client

        gateway.app.dependency_overrides[gateway.get_service_client] = service_client
        try:
            with patch.object(gateway, "AUDIO_ENGINE_URL", "http://audio-engine:8000"), \
                 patch.object(gateway, "RAG_ENGINE_URL", "http://rag-engine:8000"), \
                 TestClient(gateway.app) as client:
                response = client.post(
                    "/analyze_pcg",
                    files={"file": ("heart.wav", make_wav(), "audio/wav")},
                    data={"query": "systolic murmur", "top_k": "2"}
                )
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(result["audio_engine"]["sample_rate"], 2000)
                self.assertEqual(result["audio_engine"]["signal_length"], 10000)
                self.assertEqual(result["audio_engine"]["mfcc_shape"][0], 13)
                self.assertEqual(result["rag"]["results"], [passage])
                processing.search.assert_called_once_with("systolic murmur", 2)

                # A corrupt WAV must stop the flow before guideline retrieval.
                processing.search.reset_mock()
                response = client.post(
                    "/analyze_pcg",
                    files={"file": ("corrupt.wav", b"invalid WAV", "audio/wav")},
                    data={"query": "systolic murmur"}
                )
                self.assertEqual(response.status_code, 400)
                processing.search.assert_not_called()
        finally:
            gateway.app.dependency_overrides.clear()


if __name__ == "__main__":
    unittest.main()
