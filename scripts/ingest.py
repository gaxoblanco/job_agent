# scripts/ingest.py
# job_agent — ingesta incremental de todas las fuentes persistidas.
#
# Fuentes:
#   1. data/cv/*.pdf  — extracción con pdfplumber, página por página
#   2. data/cv/*.md   — lectura directa (fallback si el PDF no es procesable)
#   3. GitHub         — repos starred o pinneados (si GITHUB_TOKEN configurado)
#   4. HuggingFace    — modelos y spaces (si HF_USERNAME configurado)
#
# Detección de cambios:
#   - CV (PDF/MD): hash MD5 del archivo
#   - GitHub: updated_at del repo
#   - HuggingFace: sin cambio incremental — siempre re-ingesta (son pocos items)
#
# Uso:
#   python scripts/ingest.py           # incremental
#   python scripts/ingest.py --reset   # borra todo y re-ingesta desde cero

import sys
import json
import hashlib
import argparse
from pathlib import Path

import chromadb
import pdfplumber
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

# Agregar raíz al path para imports de app/ y connectors/
ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

load_dotenv(ROOT_DIR / ".env")

from app.config import (
    CHROMA_HOST, CHROMA_PORT, CHROMA_COLLECTION,
    EMBED_MODEL, EMBED_BASE_URL,
    GITHUB_TOKEN, GITHUB_USERNAME,
    HF_USERNAME,
)

# ── Paths ─────────────────────────────────────────────────────────────────────

CV_DIR     = ROOT_DIR / "data" / "cv"
STATE_FILE = CV_DIR / ".ingest_state.json"

# ── Parámetros de chunking ────────────────────────────────────────────────────
# CV: chunks pequeños para mayor precisión en matching. Ver docs/FUENTES.md.

CV_CHUNK_SIZE    = 400
CV_CHUNK_OVERLAP = 40

# GitHub/HF: usualmente un solo chunk por item (descripciones cortas)
PROFILE_CHUNK_SIZE    = 500
PROFILE_CHUNK_OVERLAP = 50

SEPARADORES = ["\n\n", "\n", ". ", " "]

BATCH_SIZE = 10  # chunks por upsert a ChromaDB

# ── Hashes / estado ───────────────────────────────────────────────────────────

def calcular_hash(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()

def cargar_estado() -> dict:
    if STATE_FILE.exists():
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}

def guardar_estado(estado: dict) -> None:
    CV_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(estado, f, indent=2)

# ── ChromaDB ──────────────────────────────────────────────────────────────────

def conectar_chroma() -> chromadb.HttpClient:
    print(f"[chroma] Conectando a {CHROMA_HOST}:{CHROMA_PORT}...")
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    client.heartbeat()
    print("[chroma] Conexión OK")
    return client

def obtener_coleccion(client: chromadb.HttpClient, reset: bool) -> chromadb.Collection:
    if reset:
        print(f"[chroma] Borrando colección '{CHROMA_COLLECTION}'...")
        try:
            client.delete_collection(CHROMA_COLLECTION)
        except Exception:
            pass
    collection = client.get_or_create_collection(
        name     = CHROMA_COLLECTION,
        metadata = {"hnsw:space": "cosine"},
    )
    print(f"[chroma] Colección lista ({collection.count()} documentos existentes)")
    return collection

def borrar_chunks(collection: chromadb.Collection, fuente: str) -> None:
    """Borra todos los chunks de una fuente específica."""
    results = collection.get(where={"fuente": fuente})
    if results["ids"]:
        collection.delete(ids=results["ids"])
        print(f"[chroma] Borrados {len(results['ids'])} chunks de '{fuente}'")

def upsert_chunks(
    chunks     : list[dict],
    collection : chromadb.Collection,
    embeddings : OllamaEmbeddings,
) -> None:
    """Vectoriza y sube chunks a ChromaDB en lotes."""
    for i in range(0, len(chunks), BATCH_SIZE):
        lote     = chunks[i : i + BATCH_SIZE]
        textos   = [c["texto"] for c in lote]
        vectores = embeddings.embed_documents(textos)
        collection.upsert(
            ids        = [c["id"] for c in lote],
            documents  = textos,
            embeddings = vectores,
            metadatas  = [c["metadata"] for c in lote],
        )

# ── Fuente 1 — CVs (PDF y Markdown) ──────────────────────────────────────────

def detectar_cambios_cv(estado_guardado: dict) -> tuple[list[Path], list[str]]:
    """
    Compara hashes MD5 de los archivos actuales en data/cv/ con el estado guardado.
    Retorna (a_ingestar, eliminados).
    """
    CV_DIR.mkdir(parents=True, exist_ok=True)

    archivos_actuales = {
        str(p.relative_to(ROOT_DIR)): p
        for p in CV_DIR.iterdir()
        if p.suffix.lower() in (".pdf", ".md") and not p.name.startswith(".")
    }

    a_ingestar = []
    eliminados = []

    for key, path in archivos_actuales.items():
        hash_actual = calcular_hash(path)
        if hash_actual != estado_guardado.get(key):
            estado = "nuevo" if key not in estado_guardado else "modificado"
            print(f"[cambio] {estado}: {key}")
            a_ingestar.append(path)
        else:
            print(f"[skip]   sin cambios: {key}")

    for key in estado_guardado:
        if key.startswith("data/cv/") and key not in archivos_actuales:
            print(f"[cambio] eliminado: {key}")
            eliminados.append(key)

    return a_ingestar, eliminados


def extraer_texto_pdf(path: Path) -> list[tuple[str, int]]:
    """
    Extrae texto de un PDF página por página.
    Retorna lista de (texto, num_pagina). Omite páginas vacías.
    """
    paginas = []
    try:
        with pdfplumber.open(path) as pdf:
            for i, pagina in enumerate(pdf.pages):
                texto = pagina.extract_text()
                if texto and texto.strip():
                    paginas.append((texto.strip(), i + 1))  # base 1
    except Exception as e:
        print(f"[pdf] Error extrayendo {path.name}: {e}")
    return paginas


def procesar_cv(path: Path) -> list[dict]:
    """
    Procesa un CV (PDF o Markdown) y retorna lista de chunks con metadata.

    Metadata:
        tipo    : "cv"
        fuente  : nombre del archivo sin extensión
        formato : "pdf" | "md"
        pagina  : int | None (None para .md)
        chunk   : índice del chunk
    """
    fuente  = path.stem
    formato = path.suffix.lower().lstrip(".")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = CV_CHUNK_SIZE,
        chunk_overlap = CV_CHUNK_OVERLAP,
        separators    = SEPARADORES,
    )

    chunks = []

    if formato == "pdf":
        paginas = extraer_texto_pdf(path)
        if not paginas:
            print(f"[warn] {path.name} — sin texto extraíble (¿PDF escaneado?). Usar .md como alternativa.")
            return []
        for texto_pagina, num_pagina in paginas:
            partes = splitter.split_text(texto_pagina)
            for i, parte in enumerate(partes):
                chunks.append({
                    "id"      : f"cv_{fuente}_p{num_pagina}_c{i}",
                    "texto"   : parte,
                    "metadata": {
                        "tipo"   : "cv",
                        "fuente" : fuente,
                        "formato": "pdf",
                        "pagina" : num_pagina,
                        "chunk"  : len(chunks),  # índice global dentro del archivo
                    },
                })

    elif formato == "md":
        contenido = path.read_text(encoding="utf-8").strip()
        if not contenido:
            return []
        partes = splitter.split_text(contenido)
        for i, parte in enumerate(partes):
            chunks.append({
                "id"      : f"cv_{fuente}_c{i}",
                "texto"   : parte,
                "metadata": {
                    "tipo"   : "cv",
                    "fuente" : fuente,
                    "formato": "md",
                    "pagina" : None,
                    "chunk"  : i,
                },
            })

    return chunks


def ingestar_cv(
    path       : Path,
    collection : chromadb.Collection,
    embeddings : OllamaEmbeddings,
) -> None:
    borrar_chunks(collection, path.stem)
    chunks = procesar_cv(path)
    if not chunks:
        return
    upsert_chunks(chunks, collection, embeddings)
    print(f"[ok]  {path.name} → {len(chunks)} chunks")


# ── Fuente 2 — GitHub ─────────────────────────────────────────────────────────

def ingestar_github(
    collection : chromadb.Collection,
    embeddings : OllamaEmbeddings,
    estado     : dict,
) -> dict:
    """
    Fetch de repos pinneados via GraphQL y vectorización.
    Usa el conector original del rag_bot (get_github_projects).
    Sin detección incremental — repos pinneados cambian poco, siempre re-ingesta.
    Retorna el estado actualizado.
    """
    if not GITHUB_TOKEN:
        print("[github] GITHUB_TOKEN no configurado — omitiendo fuente")
        return estado

    from connectors.github_connector import get_github_projects

    repos = get_github_projects()
    if not repos:
        return estado

    # Borrar todos los chunks de github antes de re-ingestar
    results = collection.get(where={"tipo": "github"})
    if results["ids"]:
        collection.delete(ids=results["ids"])

    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = PROFILE_CHUNK_SIZE,
        chunk_overlap = PROFILE_CHUNK_OVERLAP,
        separators    = SEPARADORES,
    )

    estado_nuevo = dict(estado)

    for repo in repos:
        # El conector original devuelve: nombre, descripcion, lenguaje, readme, url
        texto = " ".join(filter(None, [
            repo.get("descripcion", ""),
            repo.get("lenguaje", ""),
            repo.get("readme", ""),
        ])).strip()

        if not texto:
            continue

        partes = splitter.split_text(texto)
        chunks = [
            {
                "id"      : f"github_{repo['nombre']}_c{i}",
                "texto"   : parte,
                "metadata": {
                    "tipo"  : "github",
                    "fuente": repo["nombre"],
                    "url"   : repo.get("url", ""),
                    "chunk" : i,
                },
            }
            for i, parte in enumerate(partes)
        ]

        upsert_chunks(chunks, collection, embeddings)
        print(f"[ok]  {repo['nombre']} (github) → {len(chunks)} chunks")
        estado_nuevo[f"github_{repo['nombre']}"] = "pinned"

    return estado_nuevo


# ── Fuente 3 — HuggingFace ────────────────────────────────────────────────────

def ingestar_huggingface(
    collection : chromadb.Collection,
    embeddings : OllamaEmbeddings,
) -> None:
    """
    Fetch de modelos y spaces via el conector original del rag_bot (get_hf_all).
    Sin detección incremental — siempre re-ingesta (son pocos items).
    """
    if not HF_USERNAME:
        print("[huggingface] HF_USERNAME no configurado — omitiendo fuente")
        return

    from connectors.huggingface_connector import get_hf_all

    resultado = get_hf_all()
    modelos   = resultado.get("modelos", [])
    spaces    = resultado.get("spaces", [])
    items     = modelos + spaces

    if not items:
        return

    # Borrar todos los chunks de HF antes de re-ingestar
    results = collection.get(where={"tipo": "huggingface"})
    if results["ids"]:
        collection.delete(ids=results["ids"])

    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = PROFILE_CHUNK_SIZE,
        chunk_overlap = PROFILE_CHUNK_OVERLAP,
        separators    = SEPARADORES,
    )

    for item in items:
        # Modelos tienen "task", spaces tienen "sdk"
        subtipo = "model" if "task" in item else "space"
        extra   = item.get("task") or item.get("sdk") or ""

        texto = " ".join(filter(None, [
            item.get("descripcion", ""),
            extra,
        ])).strip()

        if not texto:
            continue

        nombre_safe = item["nombre"].replace("/", "_")
        partes = splitter.split_text(texto)
        chunks = [
            {
                "id"      : f"hf_{nombre_safe}_c{i}",
                "texto"   : parte,
                "metadata": {
                    "tipo"   : "huggingface",
                    "fuente" : item["nombre"],
                    "subtipo": subtipo,
                    "url"    : item.get("url", ""),
                    "chunk"  : i,
                },
            }
            for i, parte in enumerate(partes)
        ]

        upsert_chunks(chunks, collection, embeddings)
        print(f"[ok]  {item['nombre']} ({subtipo}) → {len(chunks)} chunks")

# ── Verificación ──────────────────────────────────────────────────────────────

def verificar_query(collection: chromadb.Collection, embeddings: OllamaEmbeddings) -> None:
    print("\n[test] Verificando retrieval...")
    query   = "experiencia profesional Python desarrollo"
    vector  = embeddings.embed_query(query)
    results = collection.query(query_embeddings=[vector], n_results=3)
    for i, (doc, meta) in enumerate(
        zip(results["documents"][0], results["metadatas"][0])
    ):
        print(f"  [{i+1}] {meta.get('tipo','?')} / {meta.get('fuente','?')}: {doc[:80]}...")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true",
                        help="Borra la colección y re-ingesta todo desde cero")
    args = parser.parse_args()

    print("=" * 60)
    print("job_agent — ingesta incremental")
    print("=" * 60)

    client     = conectar_chroma()
    collection = obtener_coleccion(client, reset=args.reset)

    print(f"\n[ollama] Cargando embeddings: {EMBED_MODEL}")
    embeddings = OllamaEmbeddings(
        model    = EMBED_MODEL,
        base_url = EMBED_BASE_URL,
    )

    estado = {} if args.reset else cargar_estado()
    estado_nuevo = dict(estado)

    # ── 1. CVs ────────────────────────────────────────────────────────────────
    print(f"\n[cv] Escaneando {CV_DIR}...")
    a_ingestar, eliminados = detectar_cambios_cv(estado)

    for key in eliminados:
        borrar_chunks(collection, Path(key).stem)
        del estado_nuevo[key]

    for path in a_ingestar:
        ingestar_cv(path, collection, embeddings)
        key = str(path.relative_to(ROOT_DIR))
        estado_nuevo[key] = calcular_hash(path)

    # ── 2. GitHub ─────────────────────────────────────────────────────────────
    print("\n[github] Procesando fuente GitHub...")
    estado_nuevo = ingestar_github(collection, embeddings, estado_nuevo)

    # ── 3. HuggingFace ────────────────────────────────────────────────────────
    print("\n[huggingface] Procesando fuente HuggingFace...")
    ingestar_huggingface(collection, embeddings)

    # ── Guardar estado y verificar ────────────────────────────────────────────
    guardar_estado(estado_nuevo)

    total = collection.count()
    print(f"\n[chroma] Total en colección: {total} chunks")

    if total > 0:
        verificar_query(collection, embeddings)

    print("\n" + "=" * 60)
    print("Ingesta completada")
    print("=" * 60)


if __name__ == "__main__":
    main()