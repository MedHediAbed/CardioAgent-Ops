"""Inference using local, trusted model artifacts. Scores are uncalibrated margins."""
import os
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent / "models"


@lru_cache(maxsize=4)
def _load_model(path, backend, modified, size):
    # File identity invalidates the cache when an artifact is replaced.
    if backend == "onnx":
        import onnxruntime as ort
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inputs = session.get_inputs()
        if len(inputs) != 1 or inputs[0].type != "tensor(float)" or inputs[0].shape[-1] != 26:
            raise ValueError("Expected one float32 input with 26 MFCC features")
        return session
    model = joblib.load(path)
    if list(model.classes_) != [0, 1] or model.n_features_in_ != 26:
        raise ValueError("Expected normal=0, abnormal=1 and 26 MFCC features")
    return model


def _artifact(backend, directory):
    if backend not in ("onnx", "joblib"):
        raise ValueError("SVM_BACKEND must be onnx or joblib")
    path = directory / f"svm_model.{backend}"
    if not path.is_file():
        raise FileNotFoundError(f"SVM {backend} model unavailable; train/export the model first")
    stat = path.stat()
    return _load_model(str(path.resolve()), backend, stat.st_mtime_ns, stat.st_size)


def check_model():
    result = predict_vector(np.zeros(26, dtype=np.float32))
    return {"backend": result["backend"], "model_name": result["model_name"], "feature_count": 26}


def predict_vector(vector):
    directory = Path(os.environ.get("SVM_MODEL_DIR", str(DEFAULT_MODEL_DIR)))
    backend = os.environ.get("SVM_BACKEND", "onnx").lower()
    X = np.asarray(vector, dtype=np.float32).reshape(1, -1)
    if X.shape != (1, 26) or not np.isfinite(X).all():
        raise ValueError("Expected exactly 26 finite MFCC features")
    model = _artifact(backend, directory)
    if backend == "onnx":
        session = model
        outputs = session.run(None, {session.get_inputs()[0].name: X})
        label = np.asarray(outputs[0]).ravel()[0]
        scores = {"raw_class_scores": np.asarray(outputs[1]).reshape(-1).tolist()} if len(outputs) > 1 else {}
    elif backend == "joblib":
        label = model.predict(X)[0]
        scores = {"decision_function": float(model.decision_function(X)[0])}
    else:
        raise ValueError("SVM_BACKEND must be onnx or joblib")
    if label not in (0, 1):
        raise ValueError("Model returned an unsupported label")
    label = int(label)
    if not all(np.isfinite(value).all() for value in scores.values()):
        raise ValueError("Model returned non-finite scores")
    return {"predicted_class": label, "prediction": ("normal", "abnormal")[label],
            "model_name": "SVM_RBF", "backend": backend, "scores": scores,
            "score_type": "uncalibrated_margin"}
