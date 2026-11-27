import logging
import os
import time

from fastapi import FastAPI, HTTPException

import config
from agents.graph import run_pipeline
from agents.schemas import AnalysisRequest, FinalReport
from clients.llm_client import LLMError
from clients.vector_client import VectorError

logger = logging.getLogger("agent-orchestrator")

app = FastAPI(title="CardioAgent - agent-orchestrator")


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
                    "llm_model": config.LLM_MODEL,
                    "audit_verdict": report.audit.verdict,
                    "severity": report.analyst.severity,
                }
            )
            mlflow.log_metrics(
                {
                    "audio_probability": request.audio.probability,
                    "n_citations": len(report.cardiologist.citations),
                    "is_grounded": float(report.audit.is_grounded),
                    "latency_s": latency_s,
                }
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Traçage MLflow ignoré : %s", exc)


@app.get("/health")
def health():
    return {"status": "ok", "service": "agent-orchestrator"}


@app.post("/orchestrate", response_model=FinalReport)
def orchestrate(request: AnalysisRequest):
    start = time.perf_counter()
    try:
        report = run_pipeline(request)
    except (LLMError, VectorError) as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    log_inference(request, report, time.perf_counter() - start)
    return report