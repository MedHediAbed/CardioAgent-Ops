from typing import Literal

from pydantic import BaseModel, Field, model_validator


# ---------- Entrée (contrat api-gateway / audio-engine) ----------
class AudioAnalysis(BaseModel):
    label: Literal["normal", "abnormal"]
    probability_abnormal: float = Field(ge=0.0, le=1.0)
    model_name: str | None = None
    version: str | None = None
    model_type: str | None = None
    run_id: str | None = None
    duration_s: float | None = Field(default=None, gt=0)


class AnalysisRequest(BaseModel):
    audio: AudioAnalysis
    patient: str = ""


class ReportRequest(BaseModel):
    """Corps de POST /report, tel qu'envoyé par l'api-gateway."""

    prediction: AudioAnalysis
    patient: str = ""
# ---------- Agent 1 : Analyste ----------
class AnalystOutput(BaseModel):
    summary: str = Field(min_length=10)
    severity: Literal["low", "moderate", "high"]
    key_findings: list[str] = Field(min_length=1)
    # Les recommandations ESC et le modèle d'embeddings sont en anglais : une requête
    # en français ramène des extraits hors sujet (bibliographie, sommaires...)
    search_query: str = Field(
        default="",
        description="Requête de recherche EN ANGLAIS (10 à 20 mots-clés cliniques) pour "
                    "retrouver dans les recommandations ESC les examens et la prise en charge adaptés",
    )


# ---------- Agent 2 : Cardiologue RAG ----------
class Citation(BaseModel):
    source: str
    excerpt: str
    score: float = Field(ge=0.0, le=1.0)


class CardiologistOutput(BaseModel):
    assessment: str = Field(min_length=10)
    recommendations: list[str] = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)


# ---------- Agent 3 : Auditeur ----------
class AuditorOutput(BaseModel):
    verdict: Literal["approved", "needs_review", "rejected"]
    is_grounded: bool
    issues: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def approved_requires_grounding(self):
        if self.verdict == "approved" and not self.is_grounded:
            raise ValueError("Un rapport 'approved' doit être ancré dans les sources ESC")
        return self


# ---------- Sortie finale ----------
class FinalReport(BaseModel):
    analyst: AnalystOutput
    cardiologist: CardiologistOutput
    audit: AuditorOutput
    disclaimer: str = (
        "Aide à la décision uniquement. Ne remplace pas l'avis d'un médecin."
    )