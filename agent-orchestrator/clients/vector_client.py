import httpx
from qdrant_client import QdrantClient

import config
from agents.schemas import Citation


class VectorError(Exception):
    """Levée quand l'embedding ou la recherche vectorielle échoue."""


def embed(text: str, client: httpx.Client | None = None) -> list[float]:
    """Calcule l'embedding d'un texte via Ollama."""
    owns_client = client is None
    http = client or httpx.Client(
        base_url=config.LLM_BASE_URL, timeout=config.LLM_TIMEOUT_S
    )
    try:
        response = http.post(
            "/api/embed", json={"model": config.EMBED_MODEL, "input": text}
        )
        response.raise_for_status()
        return response.json()["embeddings"][0]
    except (httpx.HTTPError, KeyError, IndexError) as exc:
        raise VectorError(f"Échec de l'embedding : {exc}") from exc
    finally:
        if owns_client:
            http.close()


def search_guidelines(query: str, top_k: int | None = None) -> list[Citation]:
    """Renvoie les extraits ESC les plus proches de la requête."""
    vector = embed(query)
    try:
        qdrant = QdrantClient(url=config.QDRANT_URL, timeout=30)
        points = qdrant.query_points(
            collection_name=config.QDRANT_COLLECTION,
            query=vector,
            limit=top_k or config.RAG_TOP_K,
            with_payload=True,
        ).points
    except Exception as exc:
        raise VectorError(f"Échec de la recherche Qdrant : {exc}") from exc

    citations = []
    for point in points:
        payload = point.payload or {}
        citations.append(
            Citation(
                source=str(payload.get("source", "ESC 2022")),
                excerpt=str(payload.get("text", "")),
                score=min(max(point.score, 0.0), 1.0),
            )
        )
    return citations