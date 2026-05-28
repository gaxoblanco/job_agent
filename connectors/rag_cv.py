# connectors/rag_cv.py
# job_agent — retrieval de ChromaDB para el nodo evaluar_match.
# Inicializa el cliente y expone get_retriever() y recuperar_chunks().

from typing import Optional

import chromadb
from langchain_chroma import Chroma

from app.config import (
    CHROMA_HOST, CHROMA_PORT, CHROMA_COLLECTION,
    RETRIEVAL_K, RETRIEVAL_FETCH_K, RETRIEVAL_LAMBDA,
    get_embeddings,
)

# ── Singletons — se inicializan una vez al importar el módulo ─────────────────

_chroma_client : Optional[chromadb.HttpClient] = None
_vectorstore   : Optional[Chroma] = None


def _get_vectorstore() -> Chroma:
    global _chroma_client, _vectorstore
    if _vectorstore is None:
        _chroma_client = chromadb.HttpClient(
            host=CHROMA_HOST,
            port=CHROMA_PORT,
        )
        _vectorstore = Chroma(
            client             = _chroma_client,
            collection_name    = CHROMA_COLLECTION,
            embedding_function = get_embeddings(),
        )
    return _vectorstore


def get_retriever():
    """
    Retorna un retriever LangChain con MMR configurado.
    Usado por evaluar_match para recuperar chunks relevantes del perfil.
    """
    return _get_vectorstore().as_retriever(
        search_type = "mmr",
        search_kwargs = {
            "k"            : RETRIEVAL_K,
            "fetch_k"      : RETRIEVAL_FETCH_K,
            "lambda_mult"  : RETRIEVAL_LAMBDA,
        },
    )


def recuperar_chunks(query: str) -> list[dict]:
    """
    Recupera chunks relevantes para una query y los devuelve como lista de dicts.

    Formato de retorno compatible con AgentState["chunks_cv"]:
        [{"texto": str, "metadata": {"tipo", "fuente", "pagina", "chunk"}}]
    """
    retriever = get_retriever()
    docs = retriever.invoke(query)

    return [
        {
            "texto"    : doc.page_content,
            "metadata" : doc.metadata,
        }
        for doc in docs
    ]