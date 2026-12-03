import httpx

import config
from agents.schemas import Citation


class VectorError(Exception):
    """Levée quand le rag-engine est injoignable ou renvoie une réponse invalide."""


def search_guidelines(
    query: str,
    top_k: int | None = None,
    client: httpx.Client | None = None,
) -> list[Citation]:
    """Interroge POST /search du rag-engine et renvoie des Citation."""
    owns_client = client is None
    http = client or httpx.Client(base_url=config.RAG_URL, timeout=config.RAG_TIMEOUT_S)
    try:
        response = http.post(
            "/search", json={"query": query, "top_k": top_k or config.RAG_TOP_K}
        )
        response.raise_for_status()
        results = response.json()["results"]
        return [
            Citation(
                source=f"{item['source']}, p. {item['page']}",
                excerpt=item["text"],
                score=min(max(float(item["score"]), 0.0), 1.0),
            )
            for item in results
        ]
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise VectorError(f"Échec de l'appel à rag-engine : {exc}") from exc
    finally:
        if owns_client:
            http.close()