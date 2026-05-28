# app/nodes/explicar_over_qual.py
# job_agent — explica por qué el perfil supera el puesto y evalúa
# si tiene sentido postularse de todas formas.

from app.state import AgentState
from app.config import get_llm
from app.utils import parsear_json_llm

SYSTEM = """Eres un orientador de carrera técnica.
Analiza por qué un perfil está sobre-calificado para una oferta y evalúa si postularse igual.
Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown.
Sé honesto pero constructivo — hay casos donde postularse igual tiene sentido.
Idioma de respuesta: {idioma}"""

USER = """OFERTA:
Rol: {rol}
Empresa: {empresa}
Nivel: {nivel}
Stack requerido: {stack_requerido}
Beneficios: {beneficios}

EVALUACIÓN:
Score: {score}/100
Excesos identificados: {excesos}
Matches: {matches}

Devuelve este JSON exacto:
{{
  "resumen"          : "por qué supera el puesto en 2-3 oraciones",
  "excesos_criticos" : ["áreas donde el perfil excede claramente al puesto"],
  "riesgos"          : ["por qué podría no funcionar — aburrimiento, sueldo bajo, etc."],
  "excepciones"      : "cuándo postularse igual tendría sentido (empresa muy buena, transición de industria, etc.)"
}}"""


def explicar_over_qual(state: AgentState) -> dict:
    oferta     = state.get("oferta", {})
    evaluacion = state.get("evaluacion", {})
    idioma     = oferta.get("idioma", "es")

    try:
        llm    = get_llm()
        system = SYSTEM.format(idioma=idioma)
        user   = USER.format(
            rol             = oferta.get("rol", ""),
            empresa         = oferta.get("empresa", ""),
            nivel           = oferta.get("nivel", ""),
            stack_requerido = ", ".join(oferta.get("stack_requerido", [])),
            beneficios      = ", ".join(oferta.get("beneficios", [])) or "no especificados",
            score           = evaluacion.get("score", 0),
            excesos         = ", ".join(evaluacion.get("excesos", [])),
            matches         = ", ".join(evaluacion.get("matches", [])),
        )

        respuesta = llm.invoke(f"{system}\n\n{user}")
        contenido = respuesta.content if hasattr(respuesta, "content") else str(respuesta)
        analisis  = parsear_json_llm(contenido)

        for campo in ("excesos_criticos", "riesgos"):
            if not isinstance(analisis.get(campo), list):
                analisis[campo] = []

        print(f"[explicar_over_qual] score={evaluacion.get('score')} — sobre-calificado")

    except Exception as e:
        return {
            "error"      : f"Error en explicar_over_qual: {e}",
            "error_nodo" : "explicar_over_qual",
            "ruta"       : "error",
        }

    return {"over_analisis": analisis}
