# app/nodes/explicar_gaps.py
# job_agent — explica por qué el perfil no alcanza el umbral mínimo
# y propone acciones concretas para cerrar cada brecha.

from app.state import AgentState
from app.config import get_llm
from app.utils import parsear_json_llm

SYSTEM = """Eres un orientador de carrera técnica.
Analiza por qué un perfil no alcanza los requisitos de una oferta y propone acciones concretas.
Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown.
Sé constructivo y específico — no solo listar problemas, también sugerir soluciones realistas.
Idioma de respuesta: {idioma}"""

USER = """OFERTA:
Rol: {rol}
Empresa: {empresa}
Nivel: {nivel}
Stack requerido: {stack_requerido}
Requisitos: {requisitos}

EVALUACIÓN:
Score: {score}/100
Gaps identificados: {gaps}
Matches existentes: {matches}

Devuelve este JSON exacto:
{{
  "resumen"        : "por qué no alcanza el umbral en 2-3 oraciones",
  "gaps_criticos"  : ["requisitos sin ninguna cobertura en el perfil"],
  "gaps_parciales" : ["requisitos con cobertura incompleta"],
  "como_cerrarlos" : [
    {{
      "gap"    : "nombre del gap",
      "accion" : "qué estudiar o practicar",
      "tiempo" : "estimación realista para cerrarlo"
    }}
  ]
}}"""


def explicar_gaps(state: AgentState) -> dict:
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
            requisitos      = ", ".join(oferta.get("requisitos", [])),
            score           = evaluacion.get("score", 0),
            gaps            = ", ".join(evaluacion.get("gaps", [])),
            matches         = ", ".join(evaluacion.get("matches", [])),
        )

        respuesta = llm.invoke(f"{system}\n\n{user}")
        contenido = respuesta.content if hasattr(respuesta, "content") else str(respuesta)
        analisis  = parsear_json_llm(contenido)

        for campo in ("gaps_criticos", "gaps_parciales", "como_cerrarlos"):
            if not isinstance(analisis.get(campo), list):
                analisis[campo] = []

        print(f"[explicar_gaps] {len(analisis.get('gaps_criticos', []))} gaps críticos detectados")

    except Exception as e:
        return {
            "error"      : f"Error en explicar_gaps: {e}",
            "error_nodo" : "explicar_gaps",
            "ruta"       : "error",
        }

    return {"gaps_analisis": analisis}
