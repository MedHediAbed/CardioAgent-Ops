import os

# --- llm-server (Ollama) ---
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "120"))

# --- vector-db (Qdrant) ---
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "esc_guidelines")
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "4"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# --- mlflow-server ---
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "cardio-agent-inference")