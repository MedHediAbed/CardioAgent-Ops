"""Synthetic integration tests, discoverable by both Pytest and unittest."""
import csv
import io
import json
import os
import socket
import threading
import time
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import soundfile as sf
import httpx
import uvicorn
from fastapi.testclient import TestClient

from audio_processing import load_audio, preprocess_audio, extract_feature_vector
from main import app
import main as audio_main
from svm_inference import predict_vector
from training.train_svm import train_svm, make_splits, load_dataset, export_onnx, track_run


def wav_bytes(frequency=90, rate=8000, duration=0.3, stereo=False):
    t = np.arange(int(rate * duration)) / rate
    signal = 0.5 * np.sin(2 * np.pi * frequency * t)
    if stereo:
        signal = np.column_stack((signal, signal * 0.5))
    stream = io.BytesIO()
    sf.write(stream, signal, rate, format="WAV")
    return stream.getvalue()


class AudioTests(unittest.TestCase):
    def test_rejects_oversize_disguised_and_nonfinite_uploads(self):
        with TestClient(app) as client:
            with patch.object(audio_main, "MAX_UPLOAD_BYTES", 10):
                self.assertEqual(client.post("/analyze", files={"file": ("a.wav", b"x" * 11)}).status_code, 413)
            for endpoint in ("/analyze", "/predict"):
                self.assertEqual(client.post(endpoint, files={"file": ("a.wav", b"RIFFxxxxWAVEbroken")}).status_code, 400)
                stream = io.BytesIO()
                sf.write(stream, np.full(100, np.nan), 2000, format="WAV", subtype="FLOAT")
                self.assertEqual(client.post(endpoint, files={"file": ("a.wav", stream.getvalue())}).status_code, 400)

    def test_stereo_resampling_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stereo.wav"
            path.write_bytes(wav_bytes(stereo=True))
            signal, rate = load_audio(str(path))
            self.assertEqual(rate, 2000)
            self.assertEqual(signal.ndim, 1)
            self.assertEqual(len(signal), 600)
            result = preprocess_audio(str(path))
            self.assertEqual(result["signal"].shape, (10000,))
            self.assertEqual(result["mfcc"].shape, (13, 20))
            self.assertAlmostEqual(float(np.abs(result["signal"]).max()), 1.0)
            self.assertEqual(extract_feature_vector(str(path)).shape, (26,))

    def test_missing_invalid_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.wav"
            for content in (None, b"", b"not a wav"):
                if content is not None:
                    path.write_bytes(content)
                with self.assertRaises(Exception):
                    extract_feature_vector(str(path))

    def test_silence_and_truncation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "silence.wav"
            sf.write(path, np.zeros(14000), 2000)
            result = preprocess_audio(str(path))
            self.assertEqual(len(result["signal"]), 10000)
            self.assertTrue(np.isfinite(extract_feature_vector(str(path))).all())


class SVMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.dataset = cls.root / "ourdataset"
        for label, frequency in (("normal", 70), ("abnormal", 300)):
            folder = cls.dataset / "train" / label
            folder.mkdir(parents=True)
            for i in range(10):
                (folder / f"{i}.wav").write_bytes(wav_bytes(frequency + i))
        cls.output = cls.root / "models"
        cls.model, cls.report = train_svm(cls.dataset, cls.output, cv_folds=2,
                                         c_values=(0.1, 1), gamma_values=("scale",), tracking=False)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_training_save_load_metrics(self):
        self.assertEqual(self.report["train_count"], 16)
        self.assertEqual(self.report["test_count"], 4)
        self.assertEqual(self.model.named_steps["scaler"].n_samples_seen_, 16)
        loaded = joblib.load(self.output / "svm_model.joblib")
        vector = extract_feature_vector(str(self.dataset / "train/normal/0.wav"))
        self.assertIn(int(loaded.predict([vector])[0]), (0, 1))
        self.assertEqual(self.report["confusion_matrix"], [[2, 0], [0, 2]])
        self.assertEqual(json.loads((self.output / "metrics.json").read_text())["model_name"], "SVM_RBF")
        with self.assertRaises(ValueError):
            train_svm(self.dataset, self.output, tracking=False)

    def test_both_classes_and_readiness(self):
        with patch.dict(os.environ, {"SVM_MODEL_DIR": str(self.output), "SVM_BACKEND": "joblib"}):
            with TestClient(app) as client:
                self.assertEqual(client.get("/ready").status_code, 200)
                for frequency, name in ((75, "normal"), (305, "abnormal")):
                    response = client.post("/analyze?include_prediction=true", files={"file": ("a.wav", wav_bytes(frequency))})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.json()["prediction"], name)
                    self.assertEqual(response.json()["classification"]["prediction"], name)
            for invalid in (np.zeros(25), np.full(26, np.nan)):
                with self.assertRaises(ValueError):
                    predict_vector(invalid)
        with patch.dict(os.environ, {"SVM_MODEL_DIR": str(self.root / "missing"), "SVM_BACKEND": "joblib"}):
            with TestClient(app) as client:
                self.assertEqual(client.get("/ready").status_code, 503)
                self.assertEqual(client.post("/analyze?include_prediction=true", files={"file": ("a.wav", wav_bytes())}).status_code, 503)

    def test_duplicate_audio_rejected(self):
        duplicate = self.dataset / "train/normal/duplicate.wav"
        duplicate.write_bytes((self.dataset / "train/normal/0.wav").read_bytes())
        try:
            with self.assertRaisesRegex(ValueError, "Duplicate audio"):
                load_dataset(self.dataset)
        finally:
            duplicate.unlink()

    def test_prediction_over_real_http(self):
        # A real standalone Uvicorn server, using only a temporary test model.
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(app, log_level="error", lifespan="off"))
            with patch.dict(os.environ, {"SVM_MODEL_DIR": str(self.output), "SVM_BACKEND": "joblib"}):
                thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
                thread.start()
                try:
                    deadline = time.monotonic() + 10
                    while not server.started and thread.is_alive() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    self.assertTrue(server.started, "Standalone server did not start")
                    with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=20) as client:
                        self.assertEqual(client.get("/ready").status_code, 200)
                        for frequency, label in ((75, "normal"), (305, "abnormal")):
                            response = client.post("/predict", files={"file": ("heart.wav", wav_bytes(frequency))})
                            self.assertEqual(response.status_code, 200, response.text)
                            self.assertEqual(response.json()["prediction"], label)
                finally:
                    server.should_exit = True
                    thread.join(timeout=10)
                self.assertFalse(thread.is_alive(), "Test server did not stop")

    def test_local_mlflow_logging_and_registration(self):
        try:
            import mlflow
            from mlflow.tracking import MlflowClient
        except ImportError:
            if os.getenv("REQUIRE_OPTIONAL_ML") == "1":
                self.fail("MLflow is required in CI")
            self.skipTest("MLflow unavailable")
        uri = "sqlite:///" + (self.root / "tracking.db").as_posix()
        client = MlflowClient(tracking_uri=uri)
        client.create_experiment("CardioAgent-Ops-SVM", artifact_location=(self.root / "artifacts").as_uri())
        result = track_run(self.model, self.report, self.output, uri, "CardioAgent-Test-SVM")
        self.assertEqual(result["status"], "logged", result)
        run = client.get_run(result["run_id"])
        self.assertEqual(run.info.status, "FINISHED")
        self.assertIn("recall", run.data.metrics)
        self.assertTrue(client.search_model_versions("name='CardioAgent-Test-SVM'"))
        self.assertIn("evaluation.json", [item.path for item in client.list_artifacts(result["run_id"])])

    def test_group_splits(self):
        y = np.repeat([0, 1], 20)
        groups = np.repeat(np.arange(20), 2)
        train, test, cv = make_splits(y, groups, cv_folds=3)
        self.assertFalse(set(groups[train]) & set(groups[test]))
        for fit, valid in cv:
            self.assertFalse(set(groups[train][fit]) & set(groups[train][valid]))
        with self.assertRaises(ValueError):
            make_splits(np.array([0, 1]), cv_folds=2)

    def test_patient_manifest(self):
        manifest = self.root / "patients.csv"
        with manifest.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "patient_id"])
            for label in ("normal", "abnormal"):
                for i in range(10):
                    writer.writerow([f"{label}/{i}.wav", f"{label}-{i}"])
        _, _, groups, _ = load_dataset(self.dataset, manifest)
        self.assertEqual(len(np.unique(groups)), 20)
        manifest.write_text("path,patient_id\nnormal/0.wav,p1\n")
        with self.assertRaisesRegex(ValueError, "Missing patient"):
            load_dataset(self.dataset, manifest)

    def test_api_compatibility_and_prediction(self):
        with patch.dict(os.environ, {"SVM_MODEL_DIR": str(self.output), "SVM_BACKEND": "joblib"}):
            with TestClient(app) as client:
                result = client.post("/analyze", files={"file": ("test.wav", wav_bytes(), "audio/wav")})
                self.assertEqual(result.status_code, 200)
                self.assertEqual(result.json()["sample_rate"], 2000)
                self.assertEqual(result.json()["signal_length"], 10000)
                self.assertEqual(result.json()["mfcc_shape"], [13, 20])
                self.assertEqual(len(result.json()["feature_vector"]), 26)
                self.assertIsNone(result.json()["prediction"])
                predicted = client.post("/predict", files={"file": ("test.wav", wav_bytes(), "audio/wav")})
                self.assertEqual(predicted.status_code, 200, predicted.text)
                self.assertIn(predicted.json()["predicted_class"], (0, 1))
                self.assertEqual(predicted.json()["score_type"], "uncalibrated_margin")
                self.assertEqual(client.get("/health").status_code, 200)

    def test_api_missing_model_and_invalid_audio(self):
        with patch.dict(os.environ, {"SVM_MODEL_DIR": str(self.root / "missing"), "SVM_BACKEND": "joblib"}):
            with TestClient(app) as client:
                self.assertEqual(client.post("/predict", files={"file": ("a.wav", wav_bytes())}).status_code, 503)
                self.assertEqual(client.post("/analyze", files={"file": ("a.wav", wav_bytes())}).status_code, 200)
                for endpoint in ("/analyze", "/predict"):
                    self.assertEqual(client.post(endpoint).status_code, 422)
                    for name, data in (("a.mp3", b"abc"), ("a.wav", b"")):
                        self.assertEqual(client.post(endpoint, files={"file": (name, data)}).status_code, 400)
                self.assertEqual(client.post("/predict", files={"file": ("a.wav", b"bad")}).status_code, 400)
                self.assertEqual(client.post("/analyze", files={"file": ("a.wav", b"bad")}).status_code, 400)

    def test_export_failure_is_reported(self):
        with patch.dict("sys.modules", {"skl2onnx": None}):
            path = self.root / "failed.onnx"
            status = export_onnx(self.model, np.zeros((2, 26), dtype=np.float32), path)
            self.assertEqual(status["status"], "failed")
            self.assertFalse(path.exists())

    def test_tracking_failure_preserves_artifacts(self):
        with patch.dict("sys.modules", {"mlflow": None}):
            status = track_run(self.model, self.report, self.output, "http://127.0.0.1:1")
            self.assertEqual(status["status"], "skipped_or_incomplete")
            self.assertTrue((self.output / "svm_model.joblib").exists())

    def test_onnx_runtime(self):
        try:
            import onnxruntime
            import skl2onnx
        except ImportError:
            if os.getenv("REQUIRE_OPTIONAL_ML") == "1":
                self.fail("ONNX dependencies are required in CI")
            self.skipTest("ONNX dependencies unavailable")
        self.assertEqual(self.report["onnx"]["status"], "validated", self.report["onnx"])
        with patch.dict(os.environ, {"SVM_MODEL_DIR": str(self.output), "SVM_BACKEND": "onnx"}):
            for label in ("normal", "abnormal"):
                vector = extract_feature_vector(str(self.dataset / f"train/{label}/0.wav"))
                self.assertEqual(predict_vector(vector)["predicted_class"], int(self.model.predict([vector])[0]))


if __name__ == "__main__":
    unittest.main()
