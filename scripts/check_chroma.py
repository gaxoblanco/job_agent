# scripts/check_chroma.py
# job_agent — lista todas las fuentes y cantidad de chunks en ChromaDB.
# Útil para verificar que la ingesta funcionó correctamente.
#
# Uso:
#   docker exec job-agent-api python scripts/check_chroma.py

import sys
from pathlib import Path
from collections import defaultdict

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv
load_dotenv(ROOT_DIR / ".env")

import chromadb
from app.config import CHROMA_HOST, CHROMA_PORT, CHROMA_COLLECTION


def main():
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)

    try:
        client.heartbeat()
    except Exception as e:
        print(f"[error] No se pudo conectar a ChromaDB: {e}")
        sys.exit(1)

    try:
        collection = client.get_collection(CHROMA_COLLECTION)
    except Exception:
        print(f"[info] Colección '{CHROMA_COLLECTION}' no existe todavía.")
        print("       Correr: python scripts/ingest.py")
        sys.exit(0)

    total = collection.count()
    if total == 0:
        print(f"[info] Colección '{CHROMA_COLLECTION}' existe pero está vacía.")
        print("       Correr: python scripts/ingest.py")
        sys.exit(0)

    # Traer toda la metadata (sin embeddings ni documentos para ser liviano)
    results = collection.get(include=["metadatas"])

    # Agrupar por tipo → fuente → cantidad
    conteo : dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for meta in results["metadatas"]:
        tipo   = meta.get("tipo", "desconocido")
        fuente = meta.get("fuente", "desconocido")
        conteo[tipo][fuente] += 1

    # Imprimir
    print(f"\nColección: {CHROMA_COLLECTION}")
    print("─" * 50)

    for tipo in sorted(conteo):
        for fuente, n in sorted(conteo[tipo].items()):
            print(f"  [{tipo:<12}]  {fuente:<30} → {n} chunks")

    print("─" * 50)
    print(f"  Total: {total} chunks\n")


if __name__ == "__main__":
    main()
