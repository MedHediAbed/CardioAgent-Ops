import os

# --- llm-server (Ollama) ---
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "120"))

# --- rag-engine (qui interroge vector-db) ---
# En local : le port publié par docker compose (8003).
# Dans Docker : http://rag-engine:8000
RAG_URL = os.getenv("RAG_URL", "http://localhost:8003")
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))
RAG_TIMEOUT_S = float(os.getenv("RAG_TIMEOUT_S", "30"))

# --- mlflow-server ---
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "cardio-agent-inference")