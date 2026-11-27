from typing import Literal

from pydantic import BaseModel, Field, model_validator


# ---------- Entrée (venant de l'audio-engine) ----------
class AudioAnalysis(BaseModel):
    label: Literal["normal", "abnormal"]
    probability: float = Field(ge=0.0, le=1.0)
    model_name: str = "cardio_model.onnx"
    duration_s: float | None = Field(default=None, gt=0)


class PatientContext(BaseModel):
    age: int | None = Field(default=None, ge=0, le=120)
    risk_factors: list[str] = Field(default_factory=list)
    symptoms: list[str] = Field(default_factory=list)
    planned_surgery: str | None = None


class AnalysisRequest(BaseModel):
    audio: AudioAnalysis
    patient: PatientContext | None = None


# ---------- Agent 1 : Analyste ----------
class AnalystOutput(BaseModel):
    summary: str = Field(min_length=10)
    severity: Literal["low", "moderate", "high"]
    key_findings: list[str] = Field(min_length=1)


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