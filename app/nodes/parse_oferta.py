# app/nodes/parse_oferta.py
# job_agent — parsea el texto crudo de la oferta en una estructura normalizada.
# Si se pasa URL, hace fetch primero. Detecta idioma y sector.
# Ver docs/MODELO.md sección 4 para el prompt completo.

import httpx
from bs4 import BeautifulSoup

from app.state import AgentState
from app.config import get_llm
from app.utils import parsear_json_llm

FETCH_TIMEOUT    = 10    # segundos
FETCH_MAX_CHARS  = 3000  # truncar HTML extraído para no saturar el prompt
MIN_OFERTA_CHARS = 80    # mínimo para intentar parsear

IDIOMAS_VALIDOS = {"es", "en", "pt"}

SYSTEM = """Eres un extractor de información de ofertas de trabajo.
Tu tarea es analizar el texto de una oferta y devolver un JSON con la estructura exacta indicada.
No agregues campos extra. Responde ÚNICAMENTE con el JSON, sin explicación ni markdown.
Si un campo no está presente en la oferta, usa null o lista vacía [].
Detecta el idioma del texto y responde siempre en ese mismo idioma."""

USER = """Extrae la información de esta oferta de trabajo:

{oferta_texto}

Devuelve este JSON exacto:
{{
  "rol"             : "string — título del puesto",
  "empresa"         : "string — nombre de la empresa",
  "sector"          : "string — rubro/industria inferido (tech, fintech, salud, retail, etc.)",
  "nivel"           : "junior | semi-senior | senior | lead | desconocido",
  "idioma"          : "es | en | pt",
  "stack_requerido" : ["tecnologías explícitamente requeridas"],
  "stack_deseable"  : ["tecnologías nice-to-have"],
  "requisitos"      : ["habilidades requeridas — hard y soft skills"],
  "nice_to_have"    : ["habilidades deseables no técnicas"],
  "beneficios"      : ["lo que ofrece la empresa — [] si no lo menciona"],
  "modalidad"       : "remoto | presencial | híbrido | desconocido",
  "descripcion"     : "string — resumen de 2-3 oraciones del rol"
}}"""


def _fetch_url(url: str) -> str | None:
    """Hace GET de la URL y retorna el texto limpio. Retorna None si falla."""
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }
        response = httpx.get(url, timeout=FETCH_TIMEOUT, headers=headers, follow_redirects=True)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")

        # Eliminar nav, footer, scripts, styles — ruido que no aporta
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        texto = soup.get_text(separator="\n", strip=True)
        return texto[:FETCH_MAX_CHARS]

    except Exception as e:
        print(f"[parse_oferta] Fetch de URL falló: {e} — usando oferta_texto como fallback")
        return None


def parse_oferta(state: AgentState) -> dict:
    """
    Extrae la estructura de la oferta via LLM.

    Flujo:
        1. Si hay URL → fetch → usar ese texto
        2. Si fetch falla o no hay URL → usar oferta_texto
        3. Si el texto es muy corto → error
        4. LLM parsea el texto → JSON estructurado
        5. Validar y normalizar campos
    """
    texto = state.get("oferta_texto", "").strip()
    url   = state.get("oferta_url")

    # Paso 1: fetch de URL si se proporcionó
    if url:
        texto_url = _fetch_url(url)
        if texto_url and len(texto_url) >= MIN_OFERTA_CHARS:
            texto = texto_url
        # Si falla, seguimos con oferta_texto

    # Paso 2: validar que hay suficiente texto
    if len(texto) < MIN_OFERTA_CHARS:
        return {
            "error"      : f"Texto de oferta demasiado corto ({len(texto)} chars). "
                           "Pegar el texto completo de la oferta.",
            "error_nodo" : "parse_oferta",
            "ruta"       : "error",
        }

    # Paso 3: llamar al LLM
    try:
        llm    = get_llm()
        prompt = f"{SYSTEM}\n\n{USER.format(oferta_texto=texto)}"
        respuesta = llm.invoke(prompt)

        # invoke puede retornar string o AIMessage según el provider
        contenido = respuesta.content if hasattr(respuesta, "content") else str(respuesta)

        oferta = parsear_json_llm(contenido)

    except Exception as e:
        return {
            "error"      : f"Error al parsear la oferta: {e}",
            "error_nodo" : "parse_oferta",
            "ruta"       : "error",
        }

    # Paso 4: normalizar campos críticos
    idioma = oferta.get("idioma", "es")
    if idioma not in IDIOMAS_VALIDOS:
        idioma = "es"
    oferta["idioma"] = idioma

    # Asegurar que las listas sean listas (el LLM a veces devuelve strings)
    for campo in ("stack_requerido", "stack_deseable", "requisitos", "nice_to_have", "beneficios"):
        if not isinstance(oferta.get(campo), list):
            oferta[campo] = []

    print(f"[parse_oferta] rol='{oferta.get('rol')}' empresa='{oferta.get('empresa')}' "
          f"idioma={idioma} nivel={oferta.get('nivel')}")

    return {"oferta": oferta}
