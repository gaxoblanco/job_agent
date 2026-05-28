# app/nodes/evaluar_match.py
# job_agent — recupera chunks del perfil y evalúa el match via LLM.
# Es el nodo más crítico: produce el score y detecta fuera_de_rubro.
#
# Historial de cambios:
#   v1: prompt inicial — gaps genéricos, sin ancla de nivel
#   v2: gaps específicos, ancla de nivel, stack deseable no penaliza
#   v3: temperature=0 para estabilidad, instrucción explícita de verificar
#       que el candidato no tiene el skill antes de listarlo como gap

from app.state import AgentState
from app.config import get_llm, MODEL_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL
from app.utils import parsear_json_llm, formatear_chunks
from connectors.rag_cv import recuperar_chunks

SYSTEM = """Eres un evaluador experto en matching de perfiles técnicos con ofertas de trabajo.
Tu tarea es analizar qué tan bien se ajusta el perfil de un candidato a una oferta.
Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown.

Idioma de respuesta: {idioma}
Todos los campos de texto, incluyendo las listas de matches, gaps y excesos,
deben estar en el idioma indicado arriba.

Criterios de scoring (0-100):
- 90-100: el perfil excede claramente los requisitos — stack completo + experiencia extra
- 75-89:  match muy bueno — cubre el stack core con gaps menores o de nivel
- 60-74:  match aceptable — cubre el 60-70% del stack core, gaps reales pero manejables
- 40-59:  match parcial — falta más del 40% del stack core requerido
- 0-39:   match bajo — el perfil no cubre los requisitos fundamentales del puesto

Reglas de scoring por nivel:
- Si el puesto es "junior" y el candidato tiene experiencia senior: tender hacia over_qualification (>90)
- Si el puesto es "senior" y el candidato tiene perfil junior: penalizar más los gaps
- Si el nivel es "desconocido": evaluar solo por stack y experiencia

Regla sobre stack deseable vs requerido:
- El stack REQUERIDO faltante penaliza el score
- El stack DESEABLE faltante NO penaliza — es un plus, no un requisito

Regla sobre excesos:
- Si hay 3+ excesos significativos (el candidato supera claramente el nivel del puesto),
  el score debe tender hacia 90+ para reflejar over-qualification

Criterios de fuera_de_rubro:
Un puesto está fuera del rubro si la empresa opera en un sector donde
el perfil técnico del candidato no tiene aplicación real.
Ejemplos de fuera_de_rubro: dev Python/ML → empresa textil, contador, inmobiliaria sin tech.
NO es fuera_de_rubro: dev Python/ML → banco buscando ML engineer, empresa de salud con tech,
retailer con equipo de data science. El criterio es si el ROL es técnico, no solo la industria.
Si fuera_de_rubro=true, igualmente calcular el score pero indicar que no aplica.

REGLA CRÍTICA PARA GAPS:
Antes de agregar una tecnología a la lista de gaps, verificar si aparece en el perfil
del candidato. Solo es gap si el candidato genuinamente NO tiene esa tecnología.
Git, Docker, JavaScript, TypeScript, SQL, REST APIs son habilidades muy comunes —
verificar en el perfil antes de asumir que faltan."""

USER = """OFERTA:
Rol: {rol}
Empresa: {empresa}
Sector: {sector}
Nivel requerido: {nivel}
Stack requerido (penaliza si falta): {stack_requerido}
Stack deseable (no penaliza si falta): {stack_deseable}
Requisitos: {requisitos}
Descripción: {descripcion}

PERFIL DEL CANDIDATO:
{chunks_formateados}

INSTRUCCIONES PARA GAPS:
1. Leer el perfil del candidato cuidadosamente
2. Para cada tecnología del stack requerido, verificar si el candidato la tiene
3. Solo agregar a gaps lo que genuinamente NO está en el perfil
4. Un item por tecnología — NO agrupar (correcto: "AWS Lambda", incorrecto: "AWS (Lambda, EC2)")
5. Git, Docker, JavaScript, TypeScript, SQL aparecen en el perfil → NO son gaps

Devuelve este JSON exacto:
{{
  "score"               : 0-100,
  "fuera_de_rubro"      : true | false,
  "razon_fuera_de_rubro": "explicación si fuera_de_rubro=true, sino null",
  "justificacion"       : "razonamiento del score en 3-5 oraciones — mencionar nivel vs nivel requerido",
  "matches"             : ["tecnología específica que el perfil cubre — NO conceptos genéricos"],
  "gaps"                : ["tecnología del stack REQUERIDO ausente en el perfil — verificada, un item por tecnología"],
  "excesos"             : ["área donde el perfil supera claramente el nivel del puesto"]
}}"""


def _get_llm_evaluacion():
    """
    Retorna el LLM con temperature=0 para evaluaciones reproducibles.
    La misma oferta debe producir siempre el mismo score — sin variabilidad.
    """
    if MODEL_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model       = OLLAMA_MODEL,
            base_url    = OLLAMA_BASE_URL,
            temperature = 0,
        )
    # HuggingFace — usar el LLM base (temperature no configurable fácilmente)
    return get_llm()


def evaluar_match(state: AgentState) -> dict:
    """
    1. Construye query de retrieval a partir de la oferta
    2. Recupera chunks del perfil desde ChromaDB
    3. LLM evalúa match → score + fuera_de_rubro + gaps/excesos
    """
    oferta = state.get("oferta")
    if not oferta:
        return {
            "error"      : "oferta ausente en el estado",
            "error_nodo" : "evaluar_match",
            "ruta"       : "error",
        }

    # Paso 1: construir query enriquecida para retrieval
    # Estrategia: mezclar rol + muestra del stack_requerido (no solo los primeros 5
    # que pueden ser todos AWS) + keywords de IA si la oferta las menciona.
    # Esto garantiza que ChromaDB devuelva chunks relevantes de distintas áreas del CV.
    rol             = oferta.get("rol", "")
    stack_requerido = oferta.get("stack_requerido", [])
    requisitos_raw  = oferta.get("requisitos", [])

    # Tomar muestra distribuida: primeros 2 + últimos 2 + del medio
    n = len(stack_requerido)
    if n <= 5:
        muestra_stack = stack_requerido
    else:
        muestra_stack = (
            stack_requerido[:2] +
            stack_requerido[n//2:n//2 + 2] +
            stack_requerido[-1:]
        )

    # Agregar keywords de IA si la oferta las menciona — fuerza retrieval de chunks ML
    keywords_ia = []
    texto_oferta = " ".join(stack_requerido + requisitos_raw).lower()
    if any(k in texto_oferta for k in ["rag", "llm", "ml", "machine learning", "embedding"]):
        keywords_ia = ["RAG", "machine learning", "LLM"]

    query = f"{rol} {' '.join(muestra_stack + keywords_ia)} experiencia profesional"

    # Paso 2: recuperar chunks del perfil (dos queries para cubrir más área)
    try:
        chunks = recuperar_chunks(query)
        # Si el stack tiene IA y los chunks son pocos, hacer segunda query enfocada
        if len(chunks) < 4 and keywords_ia:
            chunks_ia = recuperar_chunks(f"RAG LLM machine learning embeddings experiencia")
            # Deduplicar por texto
            textos_vistos = {c["texto"] for c in chunks}
            for c in chunks_ia:
                if c["texto"] not in textos_vistos:
                    chunks.append(c)
                    textos_vistos.add(c["texto"])
    except Exception as e:
        return {
            "error"      : f"Error al recuperar chunks de ChromaDB: {e}",
            "error_nodo" : "evaluar_match",
            "ruta"       : "error",
        }

    if not chunks:
        return {
            "error"      : "ChromaDB no devolvió chunks. Verificar que la ingesta se ejecutó.",
            "error_nodo" : "evaluar_match",
            "ruta"       : "error",
        }

    # Paso 3: llamar al LLM con temperature=0 para reproducibilidad
    idioma = oferta.get("idioma", "es")

    try:
        llm    = _get_llm_evaluacion()
        system = SYSTEM.format(idioma=idioma)
        user   = USER.format(
            rol                = oferta.get("rol", ""),
            empresa            = oferta.get("empresa", ""),
            sector             = oferta.get("sector", ""),
            nivel              = oferta.get("nivel", "desconocido"),
            stack_requerido    = ", ".join(oferta.get("stack_requerido", [])),
            stack_deseable     = ", ".join(oferta.get("stack_deseable", [])) or "ninguno especificado",
            requisitos         = ", ".join(oferta.get("requisitos", [])),
            descripcion        = oferta.get("descripcion", ""),
            chunks_formateados = formatear_chunks(chunks),
        )

        prompt    = f"{system}\n\n{user}"
        respuesta = llm.invoke(prompt)
        contenido = respuesta.content if hasattr(respuesta, "content") else str(respuesta)

        evaluacion = parsear_json_llm(contenido)

    except Exception as e:
        return {
            "error"      : f"Error en LLM durante evaluación: {e}",
            "error_nodo" : "evaluar_match",
            "ruta"       : "error",
        }

    # Validar campo score
    if not isinstance(evaluacion.get("score"), (int, float)):
        return {
            "error"      : f"El LLM no devolvió un score numérico: {evaluacion.get('score')}",
            "error_nodo" : "evaluar_match",
            "ruta"       : "error",
        }

    # Normalizar listas
    for campo in ("matches", "gaps", "excesos"):
        if not isinstance(evaluacion.get(campo), list):
            evaluacion[campo] = []

    evaluacion["score"] = int(evaluacion["score"])

    print(f"[evaluar_match] score={evaluacion['score']} "
          f"fuera_de_rubro={evaluacion.get('fuera_de_rubro')} "
          f"chunks={len(chunks)}")

    return {
        "chunks_cv" : chunks,
        "evaluacion": evaluacion,
    }