from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from agents import prompts
from agents.schemas import (
    AnalysisRequest,
    AnalystOutput,
    AuditorOutput,
    CardiologistOutput,
    Citation,
    FinalReport,
)
from clients.llm_client import chat_structured
from clients.vector_client import search_guidelines


class GraphState(TypedDict, total=False):
    request: AnalysisRequest
    analysis: AnalystOutput
    citations: list[Citation]
    cardiology: CardiologistOutput
    audit: AuditorOutput


def _patient_text(request: AnalysisRequest) -> str:
    return request.patient or "non fourni"


def _context_text(citations: list[Citation]) -> str:
    if not citations:
        return "Aucun extrait disponible."
    return "\n\n".join(
        f"[{i}] ({c.source}) {c.excerpt}" for i, c in enumerate(citations, 1)
    )


def build_graph(llm=chat_structured, search=search_guidelines):
    """Construit et compile le graphe à 3 agents."""

    def analyst(state: GraphState) -> dict:
        req = state["request"]
        user = prompts.ANALYST_USER.format(
            label=req.audio.label,
            probability=req.audio.probability_abnormal,
            duration=req.audio.duration_s or "inconnue",
            patient=_patient_text(req),
        )
        return {"analysis": llm(prompts.ANALYST_SYSTEM, user, AnalystOutput)}

    def cardiologist(state: GraphState) -> dict:
        analysis = state["analysis"]
        # Requête anglaise écrite par l'analyste (documents et embeddings en anglais) ;
        # à défaut, l'ancien comportement
        query = analysis.search_query.strip() or f"{analysis.summary} {' '.join(analysis.key_findings)}"
        citations = search(query)
        user = prompts.CARDIOLOGIST_USER.format(
            analysis=analysis.model_dump_json(indent=2),
            patient=_patient_text(state["request"]),
            context=_context_text(citations),
        )
        output = llm(prompts.CARDIOLOGIST_SYSTEM, user, CardiologistOutput)
        # Guardrail : on impose les citations réellement récupérées,
        # le LLM ne peut pas en inventer.
        output = output.model_copy(update={"citations": citations})
        return {"citations": citations, "cardiology": output}

    def auditor(state: GraphState) -> dict:
        citations = state["citations"]
        # Guardrail : sans source ESC, pas d'appel LLM, jamais "approved".
        if not citations:
            return {
                "audit": AuditorOutput(
                    verdict="needs_review",
                    is_grounded=False,
                    issues=["Aucun extrait ESC récupéré : rapport non vérifiable."],
                )
            }
        user = prompts.AUDITOR_USER.format(
            analysis=state["analysis"].model_dump_json(indent=2),
            report=state["cardiology"].model_dump_json(indent=2),
            context=_context_text(citations),
        )
        return {"audit": llm(prompts.AUDITOR_SYSTEM, user, AuditorOutput)}

    graph = StateGraph(GraphState)
    graph.add_node("analyst", analyst)
    graph.add_node("cardiologist", cardiologist)
    graph.add_node("auditor", auditor)
    graph.add_edge(START, "analyst")
    graph.add_edge("analyst", "cardiologist")
    graph.add_edge("cardiologist", "auditor")
    graph.add_edge("auditor", END)
    return graph.compile()


def run_pipeline(request: AnalysisRequest, graph=None) -> FinalReport:
    """Exécute le graphe et renvoie le rapport final validé."""
    graph = graph or build_graph()
    state = graph.invoke({"request": request})
    return FinalReport(
        analyst=state["analysis"],
        cardiologist=state["cardiology"],
        audit=state["audit"],
    )