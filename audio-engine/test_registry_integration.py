"""Exercise the registry HTTP path with real WAV preprocessing and a fake model."""
import io
import unittest
from unittest.mock import patch
import wave

import numpy as np
from fastapi.testclient import TestClient

import main
import model_registry


class RegistryIntegrationTests(unittest.TestCase):
    def test_registry_predicts_every_window(self):
        class Model:
            def predict(self, windows):
                self_shape = windows.shape
                if self_shape != (4, 10000):
                    raise AssertionError(self_shape)
                return np.array([0.2, 0.4, 0.6, 0.8])

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(2000)
            wav.writeframes(b"\0\0" * 22000)
        metadata = {"version": "2", "model_type": "xgboost", "run_id": "test", "threshold": 0.5}
        with patch.object(model_registry, "_model", Model()), patch.object(model_registry, "_version", metadata):
            with TestClient(main.app) as client:
                response = client.post("/registry/predict", files={"file": ("test.wav", buf.getvalue(), "audio/wav")})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["n_windows"], 4)
        self.assertEqual(response.json()["label"], "abnormal")
        self.assertAlmostEqual(response.json()["probability_abnormal"], 0.5)

    def test_invalid_model_probabilities_are_rejected(self):
        class Model:
            def predict(self, windows):
                return np.array([float("nan")])

        with patch.object(model_registry, "_model", Model()), patch.object(model_registry, "_version", {"threshold": 0.5}):
            with self.assertRaises(ValueError):
                model_registry.predict(np.zeros((1, 10000), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
