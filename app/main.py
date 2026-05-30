# app/main.py
# job_agent — API FastAPI.
# GET  /            → dashboard HTML
# GET  /health      → healthcheck con verificación de ChromaDB y Ollama
# GET  /profile_stats → fuentes y chunks en ChromaDB (para el dashboard)
# POST /analyze     → análisis de oferta de trabajo

from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel

from app.config import get_embeddings, CHROMA_HOST, CHROMA_PORT, CHROMA_COLLECTION
from app.agent import graph

# ── Templates ─────────────────────────────────────────────────────────────────

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


# ── Warmup al arrancar ────────────────────────────────────────────────────────
# Fuerza la carga del modelo de embeddings en Ollama antes del primer request.
# Incluye retry — ChromaDB puede no estar listo inmediatamente.

@asynccontextmanager
async def lifespan(app: FastAPI):
    import time
    import chromadb

    # Esperar ChromaDB con retry
    for intento in range(10):
        try:
            client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
            client.heartbeat()
            print(f"[startup] ChromaDB listo.")
            break
        except Exception:
            print(f"[startup] ChromaDB no disponible, reintento {intento + 1}/10...")
            time.sleep(3)

    # Warmup embeddings
    print("[startup] Cargando modelo de embeddings...")
    try:
        emb = get_embeddings()
        emb.embed_query("warmup")
        print("[startup] Embeddings listos.")
    except Exception as e:
        print(f"[startup] Warning: warmup de embeddings falló — {e}")

    yield


app = FastAPI(title="job-agent", lifespan=lifespan)


# ── Schemas ───────────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    oferta_texto : str
    oferta_url   : str | None = None


class AnalyzeResponse(BaseModel):
    score          : int | None
    ruta           : str
    idioma         : str | None
    justificacion  : str | None
    oferta         : dict | None = None
    evaluacion     : dict | None = None
    carta          : str | None = None
    carta_html     : str | None = None
    gaps_analisis  : dict | None = None
    over_analisis  : dict | None = None
    rubro_analisis : dict | None = None
    empresa_info   : dict | None = None
    error          : str | None = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Sirve el dashboard HTML del job_agent."""
    return templates.TemplateResponse("dashboard.html", {"request": request})


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(request: AnalyzeRequest):
    """
    Analiza una oferta de trabajo contra el perfil del usuario.

    Retorna:
        - score 0-100
        - ruta: "match" | "gaps" | "over_qualification" | "fuera_de_rubro" | "error"
        - carta de motivación (solo si ruta="match")
        - análisis de gaps/over_qual/fuera_de_rubro según corresponda
        - info de empresa (solo si ruta="match")
    """
    if not request.oferta_texto and not request.oferta_url:
        raise HTTPException(
            status_code=422,
            detail="Se requiere oferta_texto o oferta_url",
        )

    resultado = graph.invoke({
        "oferta_texto": request.oferta_texto or "",
        "oferta_url"  : request.oferta_url,
    })

    evaluacion = resultado.get("evaluacion") or {}
    oferta     = resultado.get("oferta") or {}

    return AnalyzeResponse(
        score          = evaluacion.get("score"),
        ruta           = resultado.get("ruta", "error"),
        idioma         = oferta.get("idioma"),
        justificacion  = evaluacion.get("justificacion"),
        oferta         = oferta,
        evaluacion     = evaluacion,
        carta          = resultado.get("carta"),
        carta_html     = resultado.get("carta_html"),
        gaps_analisis  = resultado.get("gaps_analisis"),
        over_analisis  = resultado.get("over_analisis"),
        rubro_analisis = resultado.get("rubro_analisis"),
        empresa_info   = resultado.get("empresa_info"),
        error          = resultado.get("error"),
    )


@app.get("/profile_stats")
async def profile_stats():
    """
    Retorna fuentes y chunks en ChromaDB para el dashboard.
    """
    try:
        import chromadb
        client     = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        collection = client.get_collection(CHROMA_COLLECTION)
        results    = collection.get(include=["metadatas"])

        conteo: dict = defaultdict(lambda: defaultdict(int))
        for meta in results["metadatas"]:
            tipo   = meta.get("tipo", "desconocido")
            fuente = meta.get("fuente", "desconocido")
            conteo[tipo][fuente] += 1

        fuentes = [
            {"tipo": tipo, "fuente": fuente, "chunks": n}
            for tipo, fts in sorted(conteo.items())
            for fuente, n in sorted(fts.items())
        ]

        return {
            "total_chunks"  : collection.count(),
            "total_fuentes" : len(fuentes),
            "fuentes"       : fuentes,
        }

    except Exception as e:
        return {"total_chunks": 0, "total_fuentes": 0, "fuentes": [], "error": str(e)}


@app.get("/health")
async def health():
    """
    Verifica que la API, ChromaDB y Ollama están operativos.
    """
    checks = {}

    # ChromaDB
    try:
        import chromadb
        client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
        client.heartbeat()
        checks["chroma"] = "ok"
    except Exception as e:
        checks["chroma"] = f"error: {e}"

    # Ollama embeddings
    try:
        emb = get_embeddings()
        emb.embed_query("health")
        checks["ollama"] = "ok"
    except Exception as e:
        checks["ollama"] = f"error: {e}"

    status = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    return {"status": status, "checks": checks}