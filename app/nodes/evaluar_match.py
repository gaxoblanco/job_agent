# app/nodes/evaluar_match.py
# job_agent — recupera chunks del perfil y evalúa el match via LLM.
#
# Historial de cambios:
#   v1: prompt inicial — gaps genéricos, sin ancla de nivel
#   v2: gaps específicos, ancla de nivel, stack deseable no penaliza
#   v3: temperature=0, instrucción de verificar gaps antes de listar
#   v4: matching por NIVEL DE EXPERIENCIA, no solo por presencia de keywords
#       matches_completos / matches_parciales / gaps — tres niveles de fit
#       previene falsos matches como "usé Flask" = "5 años arquitectura con Flask"

from app.state import AgentState
from app.config import get_llm, MODEL_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL
from app.utils import parsear_json_llm, formatear_chunks
from connectors.rag_cv import recuperar_chunks

SYSTEM = """Eres un evaluador experto en matching de perfiles técnicos con ofertas de trabajo.
Tu tarea es analizar qué tan bien se ajusta el perfil de un candidato a una oferta.
Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown.

Idioma de respuesta: {idioma}
Todos los campos de texto deben estar en el idioma indicado arriba.

══ REGLA PRINCIPAL — MATCHING POR NIVEL, NO POR KEYWORDS ══
El matching evalúa si el candidato tiene la skill AL NIVEL que pide la oferta.
NO es suficiente que la tecnología aparezca en el perfil — debe usarla al nivel requerido.

Ejemplos de falsos matches a EVITAR:
- Oferta pide "+5 años arquitectura de software" + candidato usó Flask en proyectos
  → NO es match completo. Es match PARCIAL como mucho.
- Oferta pide "diseño de sistemas distribuidos a escala empresarial" + candidato tiene Docker
  → NO es match. Docker es una herramienta, no arquitectura distribuida.
- Oferta pide "DevSecOps y SDLC seguro" + candidato no menciona esto en su perfil
  → Es un GAP real aunque sepa programar bien.
- Oferta pide "microservicios" + candidato tiene arquitectura multi-container en proyecto personal
  → Es match PARCIAL — tiene la base, pero no la escala empresarial.

Ejemplos de falsos GAPS a EVITAR — si el candidato SÍ tiene la skill, NO es gap:
- Oferta pide "RAG" + candidato tiene RAG Chatbot en producción
  → NO es gap. Es match completo.
- Oferta pide "embeddings" + candidato tiene ChromaDB + nomic-embed-text en producción
  → NO es gap. Es match completo.
- Oferta pide "LangChain" + candidato tiene proyectos con LangChain
  → NO es gap aunque pida también LangGraph u otras herramientas relacionadas.
- Oferta pide "búsquedas vectoriales" + candidato tiene ChromaDB con MMR retrieval
  → NO es gap. Es match completo.
- Oferta pide "Knowledge Graphs" además de RAG + candidato tiene RAG pero no KG
  → Knowledge Graphs sí es gap, pero RAG NO — listarlos por separado.

══ TRES NIVELES DE MATCH ══
1. match_completo: el candidato tiene la skill AL NIVEL exacto que pide la oferta
   → suma al score sin penalización
2. match_parcial: el candidato tiene la skill pero a menor nivel o escala que la requerida
   → suma parcialmente al score (vale la mitad de un match completo)
3. gap: la skill no está en el perfil o está muy por debajo del nivel requerido
   → penaliza el score

══ SCORING (0-100) ══
Calcular como: (matches_completos * 10 + matches_parciales * 5) ajustado por importancia.

Rangos resultantes:
- 90-100: cubre todos los requisitos al nivel requerido + experiencia extra
- 75-89:  cubre los requisitos core al nivel correcto, gaps menores
- 60-74:  cubre 60-70% de los requisitos al nivel correcto
- 40-59:  cubre menos del 60% — gaps importantes en requisitos core
- 0-39:   no cubre los requisitos fundamentales del puesto

Reglas adicionales de scoring:
- Stack deseable faltante: 0 penalización
- 3+ excesos significativos → tender a 90+ (over_qualification)

══ CRITERIO FUERA_DE_RUBRO ══
True si la empresa opera en sector sin aplicación real del perfil técnico.
Ejemplos: dev Python/ML → empresa textil, contador, inmobiliaria sin tech.
NO es fuera_de_rubro: empresa de otro sector buscando rol tech (banco buscando ML engineer).

══ REGLA PARA GAPS ══
Un item por tecnología. Solo listar lo que genuinamente falta o está muy por debajo del nivel.
No listar herramientas básicas que cualquier dev tiene (Git, HTTP, JSON) a menos que
la oferta las pida explícitamente con nivel avanzado."""

USER = """
════════════════════════════════════
PASO 1 — PERFIL DEL CANDIDATO
Lee esto primero. Esta es la única fuente válida para determinar qué tiene el candidato.

Skills confirmadas del candidato (extraídas de su perfil — SOLO estas pueden ser matches):
{skills_confirmadas}
════════════════════════════════════
{chunks_formateados}

════════════════════════════════════
PASO 2 — OFERTA DE TRABAJO
Lee esto después. NO usar para inferir skills del candidato.
════════════════════════════════════
Empresa: {empresa}
Rol: {rol} — nivel requerido: {nivel}
Sector: {sector}
Descripción: {descripcion}

Stack REQUERIDO con contexto de nivel:
{stack_con_nivel}

Stack DESEABLE (no penaliza si falta):
{stack_deseable}

Requisitos: {requisitos}

════════════════════════════════════
PASO 3 — CRUCE Y VALIDACIÓN
Para cada item del stack REQUERIDO (Paso 2):
  a) Buscar evidencia LITERAL en el PERFIL (Paso 1)
  b) Si hay evidencia literal → match completo o parcial según nivel
  c) Si NO hay evidencia literal → gap, aunque aparezca en la descripción de la oferta

REGLA CRÍTICA: una tecnología que aparece en la oferta pero NO en el perfil
es un GAP, no un match. El contexto de la oferta NO es evidencia del candidato.

════════════════════════════════════
PASO 4 — VALIDACIÓN ANTI-ALUCINACIÓN
Antes de escribir el JSON, verificar cada match:
  ✓ ¿Aparece esta tecnología en el PERFIL (Paso 1)?
  ✓ ¿Hay un proyecto o experiencia concreta que lo respalde?
  ✗ Si solo aparece en la oferta → mover a gaps

Proyectos "In Production" o "live with real clients" = experiencia profesional válida.
════════════════════════════════════

Devuelve este JSON exacto:
{{
  "score"               : 0-100,
  "fuera_de_rubro"      : true | false,
  "razon_fuera_de_rubro": "explicación si true, sino null",
  "justificacion"       : "3-5 oraciones — qué evidencia concreta del perfil respalda el score",
  "matches"             : ["skill con evidencia literal en el perfil AL nivel requerido"],
  "matches_parciales"   : ["skill con evidencia en el perfil pero a menor nivel — citar el proyecto"],
  "gaps"                : ["skill del stack requerido SIN evidencia en el perfil — un item por tecnología"],
  "excesos"             : ["área donde el candidato supera claramente el nivel del puesto"]
}}"""


def _get_llm_evaluacion():
    """temperature=0 para reproducibilidad del score."""
    if MODEL_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model       = OLLAMA_MODEL,
            base_url    = OLLAMA_BASE_URL,
            temperature = 0,
        )
    return get_llm()


def _construir_stack_con_nivel(oferta: dict) -> str:
    """
    Enriquece el stack requerido con contexto de nivel inferido de la oferta.
    Le da al LLM el nivel de experiencia esperado para cada skill,
    evitando que haga matching por presencia de keyword en lugar de nivel.
    """
    stack      = oferta.get("stack_requerido", [])
    nivel      = oferta.get("nivel", "desconocido")
    descripcion = oferta.get("descripcion", "").lower()
    requisitos  = " ".join(oferta.get("requisitos", [])).lower()
    contexto    = descripcion + " " + requisitos

    # Detectar si la oferta implica uso en producción/empresarial
    es_empresarial = any(k in contexto for k in [
        "producción", "production", "escala", "scale", "empresarial",
        "enterprise", "arquitectura", "architecture", "liderazgo", "lead",
        "equipo", "team", "sdlc", "devops", "devsecops"
    ])

    nivel_str = {
        "junior"      : "uso básico, puede aprender en el trabajo",
        "semi-senior" : "uso sólido en proyectos reales",
        "senior"      : "uso avanzado en producción, toma de decisiones técnicas",
        "lead"        : "liderazgo técnico, decisiones de arquitectura, mentoring",
    }.get(nivel, "uso profesional en proyectos reales")

    sufijo = " en producción empresarial" if es_empresarial else ""

    lineas = []
    for skill in stack:
        lineas.append(f"  - {skill} — nivel esperado: {nivel_str}{sufijo}")

    return "\n".join(lineas) if lineas else "  (ninguno especificado)"


# Skills conocidas del candidato — usadas para pre-filtrar matches
# Esta lista es la fuente de verdad: si una skill no está acá ni en los chunks,
# el LLM no puede asignarla como match.
SKILLS_CANDIDATO = {
    # Lenguajes
    "python", "javascript", "typescript", "html", "css", "php", "sql",
    # Testing y debugging
    "pytest", "debugging", "debug", "testing", "unit test", "test",
    "refactoring", "refactor", "migration",
    # Frameworks backend
    "fastapi", "flask", "django",
    # Frameworks frontend
    "angular", "react", "react native", "sass", "redux", "storybook",
    # IA/ML
    "langchain", "langgraph", "chromadb", "ollama", "huggingface",
    "rag", "embeddings", "vector search", "prompt engineering",
    "pytorch", "spacy", "bert", "distilbert", "roberta", "xgboost",
    "shap", "lime", "streamlit", "transformers",
    # Infraestructura
    "docker", "nginx", "redis", "git", "github",
    # APIs y servicios
    "twilio", "google calendar api", "spotify api", "rest api",
    "fastapi", "flask",
    # Diseño
    "figma",
}


def _skills_en_chunks(chunks: list) -> set:
    """
    Extrae skills del candidato que aparecen literalmente en los chunks.
    Solo estas skills pueden ser matches — el LLM no puede inventar otras.
    """
    texto = " ".join(c.get("texto", "") for c in chunks).lower()
    encontradas = set()
    for skill in SKILLS_CANDIDATO:
        if skill.lower() in texto:
            encontradas.add(skill)
    return encontradas


def evaluar_match(state: AgentState) -> dict:
    """
    1. Multi-query retrieval para cobertura completa del perfil
    2. Construye stack_con_nivel para contexto de nivel
    3. LLM evalúa match por nivel → score + matches/parciales/gaps
    """
    oferta = state.get("oferta")
    if not oferta:
        return {
            "error"      : "oferta ausente en el estado",
            "error_nodo" : "evaluar_match",
            "ruta"       : "error",
        }

    # ── Multi-query retrieval ──────────────────────────────────────────────────
    rol             = oferta.get("rol", "")
    stack_requerido = oferta.get("stack_requerido", [])
    requisitos_raw  = oferta.get("requisitos", [])
    texto_oferta    = " ".join(stack_requerido + requisitos_raw).lower()

    stack_core = stack_requerido[:3]
    query_1    = f"{rol} {' '.join(stack_core)} experiencia"
    query_2    = "producción deployment proyecto real fullstack backend"

    if any(k in texto_oferta for k in ["rag", "llm", "genai", "machine learning",
                                        "embedding", "langchain", "langgraph"]):
        query_3 = "RAG LLM machine learning embeddings LangChain LangGraph PyTorch"
    elif any(k in texto_oferta for k in ["angular", "react", "frontend", "vue"]):
        query_3 = "frontend Angular React TypeScript componentes UI"
    elif any(k in texto_oferta for k in ["aws", "cloud", "kubernetes", "docker"]):
        query_3 = "Docker cloud infraestructura deployment contenedores"
    elif any(k in texto_oferta for k in ["arquitectura", "architecture", "microservicio",
                                          "distribuido", "sistema"]):
        query_3 = "arquitectura sistema distribuido microservicio diseño técnico liderazgo"
    elif any(k in texto_oferta for k in ["data", "sql", "analytics", "etl"]):
        query_3 = "datos SQL análisis pipeline ETL"
    else:
        query_3 = f"{' '.join(stack_requerido[-3:])} experiencia técnica"

    try:
        chunks_brutos = []
        for query in (query_1, query_2, query_3):
            chunks_brutos.extend(recuperar_chunks(query))

        textos_vistos = set()
        chunks        = []
        for c in chunks_brutos:
            texto = c.get("texto", "").strip()
            if texto and texto not in textos_vistos:
                textos_vistos.add(texto)
                chunks.append(c)

        print(f"[evaluar_match] retrieval multi-query: "
              f"brutos={len(chunks_brutos)} únicos={len(chunks)}")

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

    # ── LLM evaluación ────────────────────────────────────────────────────────
    idioma = oferta.get("idioma", "es")

    try:
        llm    = _get_llm_evaluacion()
        system = SYSTEM.format(idioma=idioma)
        # Skills confirmadas del candidato — pre-filtro anti-alucinación
        skills_en_texto = _skills_en_chunks(chunks)
        skills_str = ", ".join(sorted(skills_en_texto)) if skills_en_texto else "ver perfil completo arriba"

        user   = USER.format(
            rol                = oferta.get("rol", ""),
            empresa            = oferta.get("empresa", ""),
            sector             = oferta.get("sector", ""),
            nivel              = oferta.get("nivel", "desconocido"),
            descripcion        = oferta.get("descripcion", ""),
            stack_con_nivel    = _construir_stack_con_nivel(oferta),
            stack_deseable     = ", ".join(oferta.get("stack_deseable", [])) or "ninguno especificado",
            requisitos         = ", ".join(oferta.get("requisitos", [])),
            chunks_formateados = formatear_chunks(chunks),
            skills_confirmadas = skills_str,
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

    # Validar score
    if not isinstance(evaluacion.get("score"), (int, float)):
        return {
            "error"      : f"El LLM no devolvió score numérico: {evaluacion.get('score')}",
            "error_nodo" : "evaluar_match",
            "ruta"       : "error",
        }

    # Normalizar listas — garantizar que todos los items sean strings
    # El LLM a veces devuelve dicts con {"skill": ..., "proyecto": ...}
    for campo in ("matches", "matches_parciales", "gaps", "excesos"):
        raw = evaluacion.get(campo)
        if not isinstance(raw, list):
            evaluacion[campo] = []
        else:
            # Aplanar dicts a string si el LLM devolvió formato incorrecto
            evaluacion[campo] = [
                v.get("skill", str(v)) if isinstance(v, dict) else str(v)
                for v in raw
            ]

    # Retrocompatibilidad — mergeamos matches_parciales en matches para
    # los campos que esperan solo una lista (carta, tests existentes)
    # pero los guardamos por separado para el dashboard
    evaluacion["score"] = int(evaluacion["score"])

    print(f"[evaluar_match] score={evaluacion['score']} "
          f"fuera_de_rubro={evaluacion.get('fuera_de_rubro')} "
          f"matches={len(evaluacion['matches'])} "
          f"parciales={len(evaluacion['matches_parciales'])} "
          f"gaps={len(evaluacion['gaps'])} "
          f"chunks={len(chunks)}")

    return {
        "chunks_cv" : chunks,
        "evaluacion": evaluacion,
    }