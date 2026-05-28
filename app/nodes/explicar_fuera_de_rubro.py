# app/nodes/explicar_fuera_de_rubro.py
# job_agent — explica por qué la empresa no pertenece al rubro del perfil
# y evalúa si podría aplicar de todas formas (ej: empresa de otro sector
# buscando un ML engineer tiene sentido igual).

from app.state import AgentState
from app.config import get_llm
from app.utils import parsear_json_llm, formatear_chunks

SYSTEM = """Eres un orientador de carrera técnica.
Explica por qué una oferta de trabajo no corresponde al rubro profesional del candidato.
Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown.
Idioma de respuesta: {idioma}"""

USER = """OFERTA:
Rol: {rol}
Empresa: {empresa}
Sector de la empresa: {sector}

RAZÓN DETECTADA:
{razon}

PERFIL DEL CANDIDATO (fragmentos):
{chunks}

Devuelve este JSON exacto:
{{
  "resumen"       : "por qué la empresa/rol no corresponde al rubro del perfil",
  "sector_oferta" : "en qué sector opera la empresa",
  "sector_perfil" : "en qué sector(es) está orientado el perfil",
  "podria_aplicar": true | false,
  "razon_aplicar" : "si podria_aplicar=true, por qué podría tener sentido. Si false, null."
}}"""


def explicar_fuera_de_rubro(state: AgentState) -> dict:
    oferta     = state.get("oferta", {})
    evaluacion = state.get("evaluacion", {})
    chunks     = state.get("chunks_cv", [])
    idioma     = oferta.get("idioma", "es")

    try:
        llm    = get_llm()
        system = SYSTEM.format(idioma=idioma)
        user   = USER.format(
            rol    = oferta.get("rol", ""),
            empresa= oferta.get("empresa", ""),
            sector = oferta.get("sector", ""),
            razon  = evaluacion.get("razon_fuera_de_rubro") or "No especificada",
            chunks = formatear_chunks(chunks),
        )

        respuesta = llm.invoke(f"{system}\n\n{user}")
        contenido = respuesta.content if hasattr(respuesta, "content") else str(respuesta)
        analisis  = parsear_json_llm(contenido)

        print(f"[explicar_fuera_de_rubro] empresa='{oferta.get('empresa')}' "
              f"podria_aplicar={analisis.get('podria_aplicar')}")

    except Exception as e:
        return {
            "error"      : f"Error en explicar_fuera_de_rubro: {e}",
            "error_nodo" : "explicar_fuera_de_rubro",
            "ruta"       : "error",
        }

    return {"rubro_analisis": analisis}
