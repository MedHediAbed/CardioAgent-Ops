import os

# --- llm-server (Ollama) ---
# Noms de variables alignés sur le docker-compose (OLLAMA_URL, LLM_MODEL, TOP_K)
LLM_BASE_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "300"))  # inférence CPU lente

# --- rag-engine (qui interroge vector-db) ---
# En local : port publié par docker compose (8003). Dans Docker : http://rag-engine:8000
RAG_URL = os.getenv("RAG_URL", "http://localhost:8003")
RAG_TOP_K = int(os.getenv("TOP_K", "4"))
RAG_TIMEOUT_S = float(os.getenv("RAG_TIMEOUT_S", "30"))

# --- mlflow-server ---
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "agent-orchestrator")