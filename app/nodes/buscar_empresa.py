# app/nodes/buscar_empresa.py
# job_agent — busca información de la empresa en la web y la sintetiza via LLM.
# Solo se ejecuta en ruta "match". Si la búsqueda falla, retorna campos vacíos
# sin levantar error — la carta se genera igual con menos contexto.

from app.state import AgentState
from app.config import get_llm
from app.utils import parsear_json_llm
from connectors.web_search import buscar, formatear_resultados

SYSTEM = """Eres un analista que sintetiza información de fuentes web sobre empresas.
Tu tarea es extraer información útil para alguien evaluando si postularse.
Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown.
Idioma de respuesta: {idioma}
Si no encontraste información suficiente sobre un campo, usa "No se encontró información" — nunca inventes."""

USER = """Empresa: {empresa}
Rol evaluado: {rol}

Resultados de búsqueda:
{resultados}

Sintetiza en este JSON exacto:
{{
  "descripcion" : "qué hace la empresa en 2-3 oraciones",
  "cultura"     : "valores y forma de trabajo si se encontró info",
  "tecnologia"  : "stack tecnológico público si se mencionó",
  "pros"        : ["señales positivas — crecimiento, cultura, tech interesante"],
  "contras"     : ["señales de alerta — reviews negativas, inestabilidad, etc."],
  "fuentes"     : ["URLs consultadas"]
}}"""

EMPRESA_INFO_VACIA = {
    "descripcion": "No se encontró información",
    "cultura"    : "No se encontró información",
    "tecnologia" : "No se encontró información",
    "pros"       : [],
    "contras"    : [],
    "fuentes"    : [],
}


def buscar_empresa(state: AgentState) -> dict:
    """
    Dos búsquedas web + síntesis LLM.
    Si algo falla, retorna empresa_info con campos vacíos — no es error fatal.
    """
    oferta = state.get("oferta", {})
    empresa = oferta.get("empresa", "")
    rol     = oferta.get("rol", "")
    idioma  = oferta.get("idioma", "es")

    if not empresa:
        print("[buscar_empresa] Sin nombre de empresa — retornando info vacía")
        return {"empresa_info": EMPRESA_INFO_VACIA}

    # Dos queries distintas para cubrir más ángulos
    query_general = f'"{empresa}" empresa tecnología cultura trabajo'
    query_reviews = f'"{empresa}" {rol} reviews glassdoor opiniones empleados'

    resultados = buscar(query_general, max_results=3) + buscar(query_reviews, max_results=3)

    if not resultados:
        print(f"[buscar_empresa] Sin resultados para '{empresa}' — retornando info vacía")
        return {"empresa_info": EMPRESA_INFO_VACIA}

    # Sintetizar con LLM
    try:
        llm    = get_llm()
        system = SYSTEM.format(idioma=idioma)
        user   = USER.format(
            empresa    = empresa,
            rol        = rol,
            resultados = formatear_resultados(resultados),
        )

        respuesta = llm.invoke(f"{system}\n\n{user}")
        contenido = respuesta.content if hasattr(respuesta, "content") else str(respuesta)

        empresa_info = parsear_json_llm(contenido)

        # Normalizar listas
        for campo in ("pros", "contras", "fuentes"):
            if not isinstance(empresa_info.get(campo), list):
                empresa_info[campo] = []

        # Agregar URLs consultadas si el LLM no las incluyó
        if not empresa_info.get("fuentes"):
            empresa_info["fuentes"] = [r["url"] for r in resultados if r.get("url")]

        print(f"[buscar_empresa] '{empresa}' — {len(resultados)} resultados procesados")

    except Exception as e:
        print(f"[buscar_empresa] Error en síntesis LLM: {e} — retornando info vacía")
        empresa_info = EMPRESA_INFO_VACIA

    return {"empresa_info": empresa_info}
