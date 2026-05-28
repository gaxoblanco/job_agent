# connectors/web_search.py
# job_agent — búsqueda web para el nodo buscar_empresa.
# Provider primario: DuckDuckGo (sin API key).
# Fallback: Tavily (si TAVILY_API_KEY está configurada).

from app.config import TAVILY_API_KEY

MIN_RESULTADOS = 3   # si DuckDuckGo devuelve menos, activar fallback


def buscar(query: str, max_results: int = 5) -> list[dict]:
    """
    Ejecuta una búsqueda web y retorna lista de resultados.

    Cada resultado:
        {"titulo": str, "url": str, "snippet": str}

    Prioridad:
        1. DuckDuckGo — sin API key, liviano
        2. Tavily     — si DuckDuckGo falla o devuelve pocos resultados
    """
    resultados = _duckduckgo(query, max_results)

    if len(resultados) < MIN_RESULTADOS and TAVILY_API_KEY:
        print(f"[web_search] DuckDuckGo devolvió {len(resultados)} — activando fallback Tavily")
        resultados = _tavily(query, max_results)

    return resultados


def _duckduckgo(query: str, max_results: int) -> list[dict]:
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            raw = list(ddgs.text(query, max_results=max_results))
        return [
            {
                "titulo" : r.get("title", ""),
                "url"    : r.get("href", ""),
                "snippet": r.get("body", ""),
            }
            for r in raw
        ]
    except Exception as e:
        print(f"[web_search] DuckDuckGo falló: {e}")
        return []


def _tavily(query: str, max_results: int) -> list[dict]:
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=TAVILY_API_KEY)
        raw    = client.search(query, max_results=max_results)
        return [
            {
                "titulo" : r.get("title", ""),
                "url"    : r.get("url", ""),
                "snippet": r.get("content", ""),
            }
            for r in raw.get("results", [])
        ]
    except Exception as e:
        print(f"[web_search] Tavily falló: {e}")
        return []


def formatear_resultados(resultados: list[dict]) -> str:
    """Convierte la lista de resultados en texto para el prompt del LLM."""
    if not resultados:
        return "(sin resultados de búsqueda)"

    lineas = []
    for i, r in enumerate(resultados, 1):
        lineas.append(
            f"[{i}] {r['titulo']}\n"
            f"URL: {r['url']}\n"
            f"{r['snippet']}"
        )
    return "\n\n".join(lineas)
