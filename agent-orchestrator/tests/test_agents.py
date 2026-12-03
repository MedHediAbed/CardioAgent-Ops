import pytest
from pydantic import ValidationError

from agents.graph import build_graph, run_pipeline
from agents.schemas import (
    AnalysisRequest,
    AnalystOutput,
    AudioAnalysis,
    AuditorOutput,
    CardiologistOutput,
    Citation,
)


def fake_llm(system, user, schema):
    if schema is AnalystOutput:
        return AnalystOutput(
            summary="Souffle anormal détecté avec forte probabilité.",
            severity="high",
            key_findings=["Classe anormale", "Probabilité élevée"],
        )
    if schema is CardiologistOutput:
        return CardiologistOutput(
            assessment="Un bilan cardiologique complémentaire est indiqué.",
            recommendations=["Réaliser une échocardiographie"],
            citations=[],
        )
    if schema is AuditorOutput:
        return AuditorOutput(verdict="approved", is_grounded=True)
    raise AssertionError(f"Schéma inattendu : {schema}")


def fake_search(query):
    return [Citation(source="ESC 2022", excerpt="ETT recommandée si souffle.", score=0.9)]


def empty_search(query):
    return []


@pytest.fixture
def request_abnormal():
    return AnalysisRequest(audio=AudioAnalysis(label="abnormal", probability_abnormal=0.87))


def test_pipeline_nominal(request_abnormal):
    graph = build_graph(llm=fake_llm, search=fake_search)
    report = run_pipeline(request_abnormal, graph=graph)
    assert report.audit.verdict == "approved"
    assert report.cardiologist.citations[0].source == "ESC 2022"


def test_citations_come_from_search_not_llm(request_abnormal):
    graph = build_graph(llm=fake_llm, search=fake_search)
    report = run_pipeline(request_abnormal, graph=graph)
    assert len(report.cardiologist.citations) == 1


def test_no_citations_never_approved(request_abnormal):
    graph = build_graph(llm=fake_llm, search=empty_search)
    report = run_pipeline(request_abnormal, graph=graph)
    assert report.audit.verdict == "needs_review"
    assert report.audit.is_grounded is False


def test_approved_requires_grounding():
    with pytest.raises(ValidationError):
        AuditorOutput(verdict="approved", is_grounded=False)


def test_invalid_probability_rejected():
    with pytest.raises(ValidationError):
        AudioAnalysis(label="normal", probability_abnormal=1.5)

def test_search_uses_english_query_from_analyst(request_abnormal):
    queries = []

    def llm(system, user, schema):
        if schema is AnalystOutput:
            return AnalystOutput(summary="Souffle anormal probable.", severity="high",
                                 key_findings=["Classe anormale"],
                                 search_query="heart murmur echocardiography valvular heart disease")
        return fake_llm(system, user, schema)

    def search(query):
        queries.append(query)
        return fake_search(query)

    run_pipeline(request_abnormal, graph=build_graph(llm=llm, search=search))
    assert queries == ["heart murmur echocardiography valvular heart disease"]
