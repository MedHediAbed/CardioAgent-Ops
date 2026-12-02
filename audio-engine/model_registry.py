import hashlib
import os
import time

import numpy as np


MODEL_NAME = os.getenv("MODEL_NAME", "heart-sound-classifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
MODEL_URI = f"models:/{MODEL_NAME}@{MODEL_ALIAS}"

DEFAULT_THRESHOLD = 0.5

# After a failed load, wait this long before trying again (the MLflow client
# retries for a long time, so we do not retry on every request).
RETRY_AFTER_S = int(os.getenv("MODEL_RETRY_AFTER_S", "60"))

# Loaded lazily from the MLflow model registry, once.
_model = None
_version = None
_load_error = None
_failed_at = 0.0


def get_model():
    """
    Load the model the "production" alias points to (any of the 5 models:
    they all take the preprocessed 5 s windows as input).
    Returns None if no model is available.
    """

    global _model, _version, _load_error, _failed_at

    retry_due = _load_error is not None and time.monotonic() - _failed_at >= RETRY_AFTER_S

    if _model is None and (_load_error is None or retry_due):
        try:
            import mlflow.pyfunc
            from mlflow.tracking import MlflowClient

            version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
            if version.tags.get("recipe") != "v2-source-balanced":
                raise ValueError("Registry model is not tagged for the v2 source-balanced preprocessing")
            from benchmark_audio_processing import preprocessing_config
            config = preprocessing_config()
            expected = hashlib.sha256("\n".join(f"{k}={v}" for k, v in sorted(config.items())).encode()).hexdigest()[:16]
            if version.tags.get("preprocessing_sha") != expected:
                raise ValueError("Registry model preprocessing does not match this audio engine")
            threshold = float(version.tags.get("threshold", DEFAULT_THRESHOLD))
            if not np.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError("Registry threshold must be between 0 and 1")
            loaded = mlflow.pyfunc.load_model(MODEL_URI)
            metadata = {
                "version": version.version,
                "model_type": version.tags.get("model_type"),
                "run_id": version.run_id,
                "threshold": threshold
            }
            _model, _version = loaded, metadata
            _load_error = None
        except Exception as error:
            _load_error = str(error)
            _failed_at = time.monotonic()

    return _model


def reload_model():
    """
    Forget the cached model (e.g. after promoting a new version) and load it again.
    """

    global _model, _version, _load_error

    _model = None
    _version = None
    _load_error = None

    return get_model()


def model_status():
    return {
        "model_uri": MODEL_URI,
        "loaded": _model is not None,
        **(_version or {}),
        "error": _load_error
    }


def predict(windows: np.ndarray):
    """
    Classify one preprocessed recording, given as its 5 s windows (n, 10000).
    The probability of the recording is the mean over its windows, exactly as
    in the cross-validation of train.py.
    Returns None if no model is available.
    """

    model = get_model()

    if model is None:
        return None

    window_probabilities = np.asarray(model.predict(windows.astype(np.float32)), dtype=float)
    if window_probabilities.size != len(windows) or not np.isfinite(window_probabilities).all() or (window_probabilities < 0).any() or (window_probabilities > 1).any():
        raise ValueError("Model must return one finite probability between 0 and 1 per window")
    probability = float(window_probabilities.mean())
    threshold = _version["threshold"]

    return {
        "label": "abnormal" if probability >= threshold else "normal",
        "probability_abnormal": probability,
        "n_windows": len(window_probabilities),
        "window_probabilities": [round(float(p), 4) for p in window_probabilities],
        "model_name": MODEL_NAME,
        **_version
    }
