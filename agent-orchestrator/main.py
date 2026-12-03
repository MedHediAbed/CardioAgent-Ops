import logging
import os
import time

from fastapi import FastAPI, HTTPException

import config
from agents.graph import run_pipeline
from agents.schemas import AnalysisRequest, FinalReport, ReportRequest
from clients.llm_client import LLMError
from clients.vector_client import VectorError

logger = logging.getLogger("agent-orchestrator")

app = FastAPI(
    title="CardioAgent-Ops Agent Orchestrator",
    description="Service 4 - graphe LangGraph : Analyste -> Cardiologue RAG -> Auditeur",
    version="2.0.0",
)


def log_inference(request: AnalysisRequest, report: FinalReport, latency_s: float):
    """Trace l'inférence dans MLflow, sans jamais faire échouer la requête."""
    if os.getenv("ENABLE_MLFLOW", "1") != "1":
        return
    try:
        # Pas de longues tentatives si le serveur MLflow est éteint
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
        import mlflow

        mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
        with mlflow.start_run(run_name="inference"):
            mlflow.log_params(
                {
                    "audio_label": request.audio.label,
                    "audio_model": str(request.audio.model_name),
                    "audio_model_version": str(request.audio.version),
                    "audio_run_id": str(request.audio.run_id),
                    "llm_provider": config.LLM_PROVIDER,
                    "llm_model": config.LLM_MODEL,
                    "audit_verdict": report.audit.verdict,
                    "severity": report.analyst.severity,
                }
            )
            mlflow.log_metrics(
                {
                    "probability_abnormal": request.audio.probability_abnormal,
                    "n_citations": len(report.cardiologist.citations),
                    "is_grounded": float(report.audit.is_grounded),
                    "latency_s": latency_s,
                }
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Traçage MLflow ignoré : %s", exc)


@app.get("/")
def root():
    return {"service": "agent-orchestrator", "status": "running"}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "agent-orchestrator",
        "llm_provider": config.LLM_PROVIDER,
        "llm_model": config.LLM_MODEL,
        "llm_api_key": "set" if config.LLM_API_KEY else "missing",
    }


@app.post("/report", response_model=FinalReport)
def report(body: ReportRequest):
    """Contrat appelé par l'api-gateway : {"prediction": {...}, "patient": "..."}."""
    request = AnalysisRequest(audio=body.prediction, patient=body.patient)
    start = time.perf_counter()
    try:
        result = run_pipeline(request)
    except (LLMError, VectorError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    log_inference(request, result, time.perf_counter() - start)
    return result