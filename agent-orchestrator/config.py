import os

# --- LLM ---
# LLM_PROVIDER :
#   "ollama"    : LLM local (llm-server), sans clé - défaut historique
#   "anthropic" : API Claude, LLM_API_KEY obligatoire
#   "openai"    : toute API compatible OpenAI (OpenAI, Groq, Mistral, OpenRouter...),
#                 LLM_API_KEY + LLM_MODEL (+ LLM_BASE_URL si ce n'est pas OpenAI)
# Avec un fournisseur API, le service fine-tuning / llm-server n'est pas nécessaire.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
LLM_API_KEY = os.getenv("LLM_API_KEY", "").strip()

_DEFAULT_BASE_URL = {
    "ollama": os.getenv("OLLAMA_URL", "http://localhost:11434"),
    "anthropic": "https://api.anthropic.com",
    "openai": "https://api.openai.com/v1",
}
_DEFAULT_MODEL = {
    "ollama": os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
    "anthropic": "",
    "openai": "",   # dépend du fournisseur : LLM_MODEL obligatoire
}

if LLM_PROVIDER not in _DEFAULT_BASE_URL:
    raise ValueError(f"LLM_PROVIDER inconnu : {LLM_PROVIDER!r} (ollama, anthropic ou openai)")

LLM_BASE_URL = (os.getenv("LLM_BASE_URL") or _DEFAULT_BASE_URL[LLM_PROVIDER]).rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL") or _DEFAULT_MODEL[LLM_PROVIDER]
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "2048"))
# Modèles à raisonnement (ex. gpt-oss sur Groq) : "low" consomme beaucoup moins de tokens
# (les offres gratuites limitent les tokens par minute). Vide = paramètre non envoyé.
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "").strip()
# Attente max. quand l'API répond 429 (limite de débit), en secondes
LLM_RATE_LIMIT_WAIT_S = float(os.getenv("LLM_RATE_LIMIT_WAIT_S", "60"))
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "300"))  # inférence CPU lente (ollama)

# --- rag-engine (qui interroge vector-db) ---
# En local : port publié par docker compose (8003). Dans Docker : http://rag-engine:8000
RAG_URL = os.getenv("RAG_URL", "http://localhost:8003")
RAG_TOP_K = int(os.getenv("TOP_K", "4"))
RAG_TIMEOUT_S = float(os.getenv("RAG_TIMEOUT_S", "30"))

# --- mlflow-server ---
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MLFLOW_EXPERIMENT = os.getenv("MLFLOW_EXPERIMENT", "agent-orchestrator")
