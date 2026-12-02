import os
from typing import Literal

from fastapi import Depends, FastAPI, UploadFile, File, Form, HTTPException
import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


AUDIO_ENGINE_URL = os.getenv("AUDIO_ENGINE_URL", "http://localhost:8002").rstrip("/")
RAG_ENGINE_URL = os.getenv("RAG_ENGINE_URL", "http://localhost:8003").rstrip("/")
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://localhost:8004").rstrip("/")
REPORT_TIMEOUT_SECONDS = float(os.getenv("REPORT_TIMEOUT_SECONDS", "600"))
SERVICE_TIMEOUT_SECONDS = float(os.getenv("SERVICE_TIMEOUT_SECONDS", "120"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
if SERVICE_TIMEOUT_SECONDS <= 0 or REPORT_TIMEOUT_SECONDS <= 0 or MAX_UPLOAD_BYTES <= 0:
    raise ValueError("Timeout and upload size must be positive")


class ClassificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    status: Literal["success"]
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


class AudioResult(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    status: Literal["success"]
    filename: str
    sample_rate: Literal[2000]
    signal_length: Literal[10000]
    mfcc_shape: tuple[Literal[13], Literal[20]]
    prediction: Literal["normal", "abnormal"] | None = None
    feature_vector: list[float] | None = Field(None, min_length=26, max_length=26)
    message: str | None = None
    classification: ClassificationResult | None = None

    @model_validator(mode="after")
    def consistent_prediction(self):
        if self.classification is not None and self.prediction != self.classification.prediction:
            raise ValueError("Classification and summary prediction disagree")
        return self


class RegistryPrediction(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    label: Literal["normal", "abnormal"]
    probability_abnormal: float = Field(ge=0, le=1)
    threshold: float = Field(default=0.5, ge=0, le=1)
    n_windows: int | None = Field(default=None, ge=1)
    window_probabilities: list[float] | None = None
    duration_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_prediction(self):
        if self.label != ("abnormal" if self.probability_abnormal >= self.threshold else "normal"):
            raise ValueError("Prediction label and threshold disagree")
        if self.window_probabilities is not None:
            if not self.window_probabilities or any(not 0 <= value <= 1 for value in self.window_probabilities):
                raise ValueError("Window probabilities must be between 0 and 1")
            if self.n_windows is not None and len(self.window_probabilities) != self.n_windows:
                raise ValueError("Window count does not match probabilities")
        return self


class GatewayResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    status: Literal["success", "partial"]
    filename: str
    size_bytes: int = Field(gt=0)
    message: str
    audio_engine: AudioResult
    rag: dict | None
    prediction: dict | None = None
    report: dict | None = None
    report_error: str | None = None
    duration_s: float | None = None


async def get_service_client():
    # Internal service requests should not inherit workstation proxy settings.
    trust_env = os.getenv("SERVICE_TRUST_ENV", "false").lower() == "true"
    async with httpx.AsyncClient(timeout=SERVICE_TIMEOUT_SECONDS, trust_env=trust_env) as client:
        yield client


async def call_service(client, service, url, **kwargs):
    try:
        response = await client.post(url, **kwargs)
        response.raise_for_status()
    except httpx.TimeoutException as error:
        raise HTTPException(status_code=504, detail=f"{service} timed out") from error
    except httpx.RequestError as error:
        raise HTTPException(status_code=503, detail=f"{service} is unavailable") from error
    except httpx.HTTPStatusError as error:
        raise HTTPException(
            status_code=502,
            detail=f"{service} returned HTTP {error.response.status_code}"
        ) from error

    try:
        result = response.json()
    except ValueError as error:
        raise HTTPException(status_code=502, detail=f"{service} returned invalid JSON") from error

    if not isinstance(result, dict):
        raise HTTPException(status_code=502, detail=f"{service} returned an invalid response")

    return result


# Create the FastAPI application
app = FastAPI(
    title="CardioAgent-Ops API Gateway",
    description="Service 5 - API Gateway for cardiac audio analysis",
    version="1.0.0"
)


@app.get("/")
def root():
    return {
        "service": "api-gateway",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.get("/status")
async def platform_status(client: httpx.AsyncClient = Depends(get_service_client)):
    async def probe(url):
        try:
            response = await client.get(url, timeout=30)
            try:
                detail = response.json()
            except ValueError:
                detail = "Invalid JSON response"
                return {"reachable": True, "ok": False, "detail": detail}
            return {"reachable": True, "ok": response.is_success, "detail": detail}
        except httpx.RequestError:
            return {"reachable": False, "ok": False, "detail": "Service unavailable"}

    return {"api_gateway": {"reachable": True, "ok": True},
            "audio_engine": await probe(f"{AUDIO_ENGINE_URL}/registry/ready"),
            "agent_orchestrator": await probe(f"{ORCHESTRATOR_URL}/health")}


@app.get("/model")
async def model_info(client: httpx.AsyncClient = Depends(get_service_client)):
    try:
        response = await client.get(f"{AUDIO_ENGINE_URL}/model")
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        return result
    except httpx.TimeoutException as error:
        raise HTTPException(504, "audio-engine timed out") from error
    except httpx.RequestError as error:
        raise HTTPException(503, "audio-engine is unavailable") from error
    except (httpx.HTTPStatusError, ValueError) as error:
        raise HTTPException(502, "audio-engine returned an invalid response") from error


@app.post("/analyze_pcg", response_model=GatewayResponse, response_model_exclude_unset=True)
async def analyze_pcg(
    file: UploadFile = File(...),
    query: str | None = Form(None, description="Optional clinical question for ESC guideline retrieval"),
    top_k: int = Form(4, ge=1, le=20),
    patient: str | None = Form(None, description="Patient context; include to request an agent report"),
    with_report: bool | None = Form(None, description="Request a registry prediction and optionally a report"),
    client: httpx.AsyncClient = Depends(get_service_client)
):

    # Check that a file was provided
    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="No file provided"
        )

    # Check that the uploaded file is a WAV file
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(
            status_code=400,
            detail="Only .wav files are accepted"
        )

    # Read the audio file
    audio_data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(audio_data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="WAV upload exceeds MAX_UPLOAD_BYTES")

    # Check that the file is not empty
    if len(audio_data) == 0:
        raise HTTPException(
            status_code=400,
            detail="The WAV file is empty"
        )

    if len(audio_data) < 12 or audio_data[:4] not in (b"RIFF", b"RF64") or audio_data[8:12] != b"WAVE":
        raise HTTPException(status_code=400, detail="Invalid WAV file signature")

    if query is not None:
        query = query.strip()
        if not query:
            raise HTTPException(status_code=400, detail="The clinical question is empty")

    audio_result = await call_service(
        client,
        "audio-engine",
        f"{AUDIO_ENGINE_URL}/analyze",
        files={"file": (file.filename, audio_data, "audio/wav")}
    )

    try:
        audio_result = AudioResult.model_validate(audio_result).model_dump(mode="json", exclude_unset=True)
    except ValidationError as error:
        raise HTTPException(status_code=502, detail="audio-engine returned an invalid response") from error

    rag_result = None
    if query is not None:
        rag_result = await call_service(
            client,
            "rag-engine",
            f"{RAG_ENGINE_URL}/search",
            json={"query": query, "top_k": top_k}
        )
        if not isinstance(rag_result.get("results"), list):
            raise HTTPException(status_code=502, detail="rag-engine returned an invalid response")

    output = {
        "status": "success",
        "filename": file.filename,
        "size_bytes": len(audio_data),
        "message": "Audio processing completed successfully",
        "audio_engine": audio_result,
        "rag": rag_result
    }
    if with_report is not None or patient is not None:
        prediction = await call_service(
            client, "audio-engine", f"{AUDIO_ENGINE_URL}/registry/predict",
            files={"file": (file.filename, audio_data, "audio/wav")},
        )
        try:
            prediction = RegistryPrediction.model_validate(prediction).model_dump(mode="json", exclude_unset=True)
        except ValidationError as error:
            raise HTTPException(502, "audio-engine returned an invalid prediction") from error
        output.update(prediction=prediction, duration_s=prediction.get("duration_s"))
        if with_report is True or (with_report is None and patient is not None):
            try:
                report = await call_service(
                    client, "agent-orchestrator", f"{ORCHESTRATOR_URL}/report",
                    json={"prediction": prediction, "patient": patient or ""},
                    timeout=REPORT_TIMEOUT_SECONDS,
                )
                output["report"] = report
            except HTTPException as error:
                if with_report is None:
                    raise
                output.update(status="partial", report=None, report_error=error.detail)
    return output
