import os

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
import httpx


AUDIO_ENGINE_URL = os.getenv("AUDIO_ENGINE_URL", "http://localhost:8002")
ORCHESTRATOR_URL = os.getenv("ORCHESTRATOR_URL", "http://localhost:8004")

# Create the FastAPI application
app = FastAPI(
    title="CardioAgent-Ops API Gateway",
    description="Service 5 - API Gateway for cardiac audio analysis",
    version="1.1.0"
)


def error_detail(response: httpx.Response):
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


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
async def platform_status():
    """
    State of the services behind the gateway (used by the web UI).
    """

    # The first /ready loads the model from MLflow: give it time
    async with httpx.AsyncClient(timeout=30) as client:

        async def probe(url: str):
            try:
                response = await client.get(url)
                return {"reachable": True, "ok": response.status_code < 400, "detail": response.json()}
            except (httpx.HTTPError, ValueError) as error:
                return {"reachable": False, "ok": False, "detail": str(error) or type(error).__name__}

        audio = await probe(f"{AUDIO_ENGINE_URL}/ready")
        orchestrator = await probe(f"{ORCHESTRATOR_URL}/health")

    # The orchestrator answers /health even when the LLM or the RAG is down
    if orchestrator["ok"] and isinstance(orchestrator["detail"], dict):
        orchestrator["ok"] = orchestrator["detail"].get("status") in ("healthy", "ok")

    return {
        "api_gateway": {"reachable": True, "ok": True},
        "audio_engine": audio,
        "agent_orchestrator": orchestrator
    }


@app.get("/model")
async def model_info():
    """
    Production heart-sound model served by the audio-engine.
    """

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(f"{AUDIO_ENGINE_URL}/model")
            response.raise_for_status()
    except httpx.HTTPError as error:
        raise HTTPException(status_code=502, detail=f"audio-engine unavailable: {str(error)}")

    return response.json()


@app.post("/analyze_pcg")
async def analyze_pcg(
    file: UploadFile = File(...),
    patient: str = Form("", description="Free text: age, sex, symptoms..."),
    with_report: bool = Form(True, description="Also write the clinical note (LLM + ESC guidelines)")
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
    audio_data = await file.read()

    # Check that the file is not empty
    if len(audio_data) == 0:
        raise HTTPException(
            status_code=400,
            detail="The WAV file is empty"
        )

    async with httpx.AsyncClient() as client:

        # Service 3 (audio-engine): preprocessing + heart sound classification
        try:
            response = await client.post(
                f"{AUDIO_ENGINE_URL}/analyze",
                files={"file": (file.filename, audio_data, "audio/wav")},
                timeout=120
            )
        except httpx.HTTPError as error:
            raise HTTPException(
                status_code=502,
                detail=f"audio-engine unavailable: {str(error)}"
            )

        # A bad recording is the client's error, not the gateway's
        if response.status_code in (400, 422):
            raise HTTPException(status_code=422, detail=error_detail(response))

        if response.is_error:
            raise HTTPException(
                status_code=502,
                detail=f"audio-engine failed: {error_detail(response)}"
            )

        audio_result = response.json()
        prediction = audio_result["prediction"]

        recording = {
            "filename": file.filename,
            "duration_s": audio_result.get("duration_s"),
            "n_windows": audio_result.get("n_windows")
        }

        # No model in the MLflow registry yet -> nothing to explain
        if not isinstance(prediction, dict):
            return {
                "status": "partial",
                **recording,
                "prediction": None,
                "report": None,
                "report_error": "no model available in the MLflow registry"
            }

        if not with_report:
            return {
                "status": "success",
                **recording,
                "prediction": prediction,
                "report": None,
                "report_error": None
            }

        # Service 4 (agent-orchestrator): LLM + RAG clinical note.
        # If it fails, the prediction is still returned.
        try:
            response = await client.post(
                f"{ORCHESTRATOR_URL}/report",
                json={"prediction": prediction, "patient": patient},
                timeout=600   # the local LLM is slow on CPU
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            return {
                "status": "partial",
                **recording,
                "prediction": prediction,
                "report": None,
                "report_error": f"agent-orchestrator failed: {error_detail(error.response)}"
            }
        except httpx.HTTPError as error:
            return {
                "status": "partial",
                **recording,
                "prediction": prediction,
                "report": None,
                "report_error": f"agent-orchestrator unavailable: {str(error) or type(error).__name__}"
            }

    return {
        "status": "success",
        **recording,
        "prediction": prediction,
        "report": response.json(),
        "report_error": None
    }
