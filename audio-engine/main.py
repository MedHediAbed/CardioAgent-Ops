"""Standalone audio preprocessing and classification API."""
import io
import logging
import os
from typing import Literal

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator
from starlette.concurrency import run_in_threadpool

from audio_processing import preprocess_audio, mfcc_to_vector
from svm_inference import predict_vector, check_model

LOG = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
if MAX_UPLOAD_BYTES < 1:
    raise ValueError("MAX_UPLOAD_BYTES must be positive")


class PredictionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    status: Literal["success"] = "success"
    filename: str
    predicted_class: Literal[0, 1]
    prediction: Literal["normal", "abnormal"]
    model_name: str
    backend: Literal["onnx", "joblib"]
    scores: dict[str, float | list[float]]
    score_type: Literal["uncalibrated_margin"]

    @model_validator(mode="after")
    def consistent_label(self):
        if self.prediction != ("normal", "abnormal")[self.predicted_class]:
            raise ValueError("Prediction label and class disagree")
        return self


class AnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    status: Literal["success"] = "success"
    filename: str
    sample_rate: Literal[2000]
    signal_length: Literal[10000]
    mfcc_shape: tuple[Literal[13], Literal[20]]
    feature_vector: list[float] = Field(min_length=26, max_length=26)
    message: str = "Audio preprocessing completed successfully"
    prediction: Literal["normal", "abnormal"] | None = None
    classification: PredictionResponse | None = None


app = FastAPI(title="CardioAgent-Ops Audio Engine", version="1.1.0",
              description="WAV preprocessing and offline-trained SVM inference")


@app.get("/")
def root():
    return {"service": "audio-engine", "status": "running"}


@app.get("/health")
def health_check():
    """Liveness is independent of model availability."""
    return {"status": "healthy"}


@app.get("/ready")
async def readiness():
    """Load and exercise the configured artifact before declaring inference ready."""
    try:
        info = await run_in_threadpool(check_model)
    except Exception as exc:
        LOG.warning("Inference readiness failed: %s", exc)
        raise HTTPException(503, "SVM artifact is missing, incompatible or unreadable") from exc
    return {"status": "ready", **info}


async def read_wav(file: UploadFile):
    if not file.filename or not file.filename.lower().endswith(".wav"):
        raise HTTPException(400, "A .wav file is required")
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "WAV upload exceeds MAX_UPLOAD_BYTES")
    if not content:
        raise HTTPException(400, "The WAV file is empty")
    try:
        return await run_in_threadpool(preprocess_audio, io.BytesIO(content))
    except (ValueError, RuntimeError, OSError, EOFError) as exc:
        LOG.info("Rejected invalid WAV: %s", exc)
        raise HTTPException(400, "Invalid WAV: audio must be finite, nonempty and at most 300 seconds") from exc


async def classify(vector, filename):
    try:
        result = await run_in_threadpool(predict_vector, vector)
        return PredictionResponse(filename=filename, **result)
    except Exception as exc:
        LOG.warning("SVM inference failed: %s", exc)
        raise HTTPException(503, "SVM artifact is missing, incompatible or unreadable") from exc


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_audio(file: UploadFile = File(...), include_prediction: bool = Query(False)):
    """Preprocessing works without a model. Explicit inference requests require one."""
    result = await read_wav(file)
    vector = mfcc_to_vector(result["mfcc"])
    prediction = await classify(vector, file.filename) if include_prediction else None
    return AnalysisResponse(filename=file.filename, sample_rate=result["sample_rate"],
                            signal_length=len(result["signal"]), mfcc_shape=result["mfcc"].shape,
                            feature_vector=vector.tolist(), classification=prediction,
                            prediction=prediction.prediction if prediction else None)


@app.post("/predict", response_model=PredictionResponse)
async def predict_audio(file: UploadFile = File(...)):
    result = await read_wav(file)
    return await classify(mfcc_to_vector(result["mfcc"]), file.filename)
