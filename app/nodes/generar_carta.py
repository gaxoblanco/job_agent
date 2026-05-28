# app/nodes/generar_carta.py
# job_agent — genera la carta de motivación.
# temperature=0.5 (más naturalidad que el resto de nodos).
# Responde en el idioma detectado en parse_oferta.

from langchain_ollama import ChatOllama
from app.state import AgentState
from app.config import get_llm, MODEL_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL, HF_API_TOKEN, HF_MODEL
from app.utils import formatear_chunks, formatear_empresa_info

SYSTEM = """Eres un redactor experto en cartas de motivación para posiciones técnicas.
Escribe una carta de motivación convincente, personal y específica.

La carta debe:
- Tener MÁXIMO 300 palabras — los recruiters no leen cartas largas
- Ser 2 párrafos concretos, no 4 párrafos genéricos
- Mencionar al menos un proyecto real del candidato por nombre
- Conectar la experiencia con los requisitos del puesto en una oración específica
- Sonar humana y directa — sin frases corporativas como "me complace postularme"
- NO incluir datos de contacto ni fecha

Escribe ÚNICAMENTE la carta, sin explicación ni comentarios.
Idioma: {idioma}"""

USER = """PUESTO:
Rol: {rol}
Empresa: {empresa}
Nivel: {nivel}
Stack requerido: {stack_requerido}
Descripción: {descripcion}
Beneficios mencionados: {beneficios}

INFORMACIÓN DE LA EMPRESA:
{empresa_info}

PERFIL DEL CANDIDATO (fragmentos relevantes):
{chunks}

ANÁLISIS DE MATCH:
Puntos fuertes: {matches}
Score: {score}/100

Escribe la carta de motivación."""


def _get_llm_carta():
    """
    Retorna el LLM con temperature=0.5 para la carta.
    La carta necesita naturalidad — el resto de nodos usa 0.2.
    """
    if MODEL_PROVIDER == "ollama":
        return ChatOllama(
            model       = OLLAMA_MODEL,
            base_url    = OLLAMA_BASE_URL,
            temperature = 0.5,
        )

    # Para HuggingFace reutilizamos el LLM base — la API no expone temperature
    # de forma simple en el wrapper actual. La naturalidad se logra via el prompt.
    return get_llm()


def generar_carta(state: AgentState) -> dict:
    """Genera la carta de motivación usando oferta + evaluacion + empresa_info + chunks."""
    oferta       = state.get("oferta", {})
    evaluacion   = state.get("evaluacion", {})
    empresa_info = state.get("empresa_info")
    chunks       = state.get("chunks_cv", [])

    idioma = oferta.get("idioma", "es")

    try:
        llm    = _get_llm_carta()
        system = SYSTEM.format(idioma=idioma)
        user   = USER.format(
            rol           = oferta.get("rol", ""),
            empresa       = oferta.get("empresa", ""),
            nivel         = oferta.get("nivel", ""),
            stack_requerido = ", ".join(oferta.get("stack_requerido", [])),
            descripcion   = oferta.get("descripcion", ""),
            beneficios    = ", ".join(oferta.get("beneficios", [])) or "no especificados",
            empresa_info  = formatear_empresa_info(empresa_info),
            chunks        = formatear_chunks(chunks),
            matches       = ", ".join(evaluacion.get("matches", [])),
            score         = evaluacion.get("score", 0),
        )

        respuesta = llm.invoke(f"{system}\n\n{user}")
        carta     = respuesta.content if hasattr(respuesta, "content") else str(respuesta)
        carta     = carta.strip()

        print(f"[generar_carta] carta generada ({len(carta)} chars, idioma={idioma})")

    except Exception as e:
        return {
            "error"      : f"Error generando la carta: {e}",
            "error_nodo" : "generar_carta",
            "ruta"       : "error",
        }

    return {"carta": carta}