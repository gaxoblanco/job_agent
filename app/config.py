# app/config.py
# job_agent — configuración centralizada.
# Ningún otro módulo llama a os.getenv() directamente.
# Ver docs/MODELO.md sección 2 para detalles de providers.

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

# ── Entorno ───────────────────────────────────────────────────────────────────

ENVIRONMENT    = os.getenv("ENVIRONMENT", "development")

# ── LLM ───────────────────────────────────────────────────────────────────────

MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "ollama")

# Ollama
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://job-agent-ollama:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

# HuggingFace Inference API
HF_API_TOKEN = os.getenv("HF_API_TOKEN")
HF_MODEL     = os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct")

# ── Embeddings ────────────────────────────────────────────────────────────────
# Siempre via Ollama — igual en desarrollo y producción

EMBED_MODEL    = os.getenv("EMBED_MODEL", "nomic-embed-text")
EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "http://job-agent-ollama:11434")

# ── ChromaDB ──────────────────────────────────────────────────────────────────

CHROMA_HOST       = os.getenv("CHROMA_HOST", "job-agent-chroma")
CHROMA_PORT       = int(os.getenv("CHROMA_PORT", "8000"))
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "job_agent_cv")

# ── Umbrales de matching ──────────────────────────────────────────────────────

MIN_SCORE = int(os.getenv("MIN_SCORE", "60"))
MAX_SCORE = int(os.getenv("MAX_SCORE", "90"))

# ── GitHub (opcional) ─────────────────────────────────────────────────────────

GITHUB_TOKEN     = os.getenv("GITHUB_TOKEN")
GITHUB_USERNAME  = os.getenv("GITHUB_USERNAME")
GITHUB_MAX_REPOS = int(os.getenv("GITHUB_MAX_REPOS", "10"))

# ── HuggingFace profile (opcional) ───────────────────────────────────────────

HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HF_API_TOKEN")
HF_USERNAME = os.getenv("HF_USERNAME")

# ── Web search ────────────────────────────────────────────────────────────────

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# ── RAG — retrieval ───────────────────────────────────────────────────────────
# k=10: más chunks por query → mejor cobertura del perfil
# fetch_k=40: pool más grande para MMR → más diversidad
# lambda=0.7: balance relevancia/diversidad

RETRIEVAL_K        = int(os.getenv("RETRIEVAL_K", "10"))
RETRIEVAL_FETCH_K  = int(os.getenv("RETRIEVAL_FETCH_K", "40"))
RETRIEVAL_LAMBDA   = float(os.getenv("RETRIEVAL_LAMBDA", "0.7"))

# ── Ingesta — chunking ────────────────────────────────────────────────────────
# Chunks más pequeños = más granularidad = mejor retrieval por skill específica
# chunk_size=200: captura bien bullets individuales del CV
# overlap=30:     mantiene contexto entre chunks contiguos

INGEST_CHUNK_SIZE    = int(os.getenv("INGEST_CHUNK_SIZE", "200"))
INGEST_CHUNK_OVERLAP = int(os.getenv("INGEST_CHUNK_OVERLAP", "30"))


# ── Factory del LLM ───────────────────────────────────────────────────────────

def get_llm():
    """
    Retorna el LLM según MODEL_PROVIDER.
    Providers:
        "ollama"       → ChatOllama local (desarrollo con GPU)
        "huggingface"  → HuggingFaceEndpoint via Inference API (producción, Raspberry Pi)
    """
    if MODEL_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        print(f"[config] LLM provider: Ollama — {OLLAMA_MODEL}")
        return ChatOllama(
            model    = OLLAMA_MODEL,
            base_url = OLLAMA_BASE_URL,
        )

    if MODEL_PROVIDER == "huggingface":
        from langchain_core.language_models.llms import LLM
        from huggingface_hub import InferenceClient
        from typing import Optional, List

        print(f"[config] LLM provider: HuggingFace — {HF_MODEL}")

        class HFInferenceLLM(LLM):
            model : str = HF_MODEL
            token : str = HF_API_TOKEN or ""

            @property
            def _llm_type(self) -> str:
                return "huggingface_inference"

            def _call(self, prompt: str, stop: Optional[List[str]] = None, **kwargs) -> str:
                client = InferenceClient(api_key=self.token)
                response = client.chat.completions.create(
                    model      = self.model,
                    messages   = [{"role": "user", "content": prompt}],
                    max_tokens = 1500,
                )
                return response.choices[0].message.content

        return HFInferenceLLM()

    raise ValueError(f"[config] MODEL_PROVIDER desconocido: {MODEL_PROVIDER}")


def get_embeddings():
    """Retorna el modelo de embeddings (siempre Ollama)."""
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(
        model    = EMBED_MODEL,
        base_url = EMBED_BASE_URL,
    )