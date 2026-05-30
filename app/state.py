# app/state.py
# job_agent — contrato de datos compartido entre todos los nodos del grafo.
# Cada nodo lee y escribe solo los campos que le corresponden.
# Ver docs/AGENTE.md sección 2 para la tabla de responsabilidades.

from typing import TypedDict, Optional


class AgentState(TypedDict):

    # ── INPUT ─────────────────────────────────────────────────────────────────
    # Seteados al inicio del grafo por app/main.py antes de invocar el grafo.

    oferta_texto : str               # texto crudo de la oferta (requerido)
    oferta_url   : Optional[str]     # URL de la oferta — si se pasa, se hace fetch

    # ── OFERTA PARSEADA ───────────────────────────────────────────────────────
    # Escrito por: parse_oferta

    oferta : Optional[dict]
    # {
    #   "rol"             : str,
    #   "empresa"         : str,
    #   "sector"          : str,   # rubro inferido (tech, fintech, salud, etc.)
    #   "nivel"           : str,   # junior | semi-senior | senior | lead | desconocido
    #   "idioma"          : str,   # es | en | pt  — todos los nodos de output usan este
    #   "stack_requerido" : list,
    #   "stack_deseable"  : list,
    #   "requisitos"      : list,
    #   "nice_to_have"    : list,
    #   "beneficios"      : list,  # [] si la oferta no los menciona
    #   "modalidad"       : str,   # remoto | presencial | híbrido | desconocido
    #   "descripcion"     : str
    # }

    # ── RETRIEVAL ─────────────────────────────────────────────────────────────
    # Escrito por: evaluar_match (antes de llamar al LLM)

    chunks_cv : Optional[list]
    # [{
    #   "texto"    : str,
    #   "metadata" : {"tipo", "fuente", "pagina", "chunk"}
    # }]

    # ── EVALUACIÓN ────────────────────────────────────────────────────────────
    # Escrito por: evaluar_match

    evaluacion : Optional[dict]
    # {
    #   "score"               : int,   # 0-100
    #   "fuera_de_rubro"      : bool,
    #   "razon_fuera_de_rubro": str | None,
    #   "justificacion"       : str,
    #   "matches"             : list,   # skills al nivel exacto requerido
    #   "matches_parciales"   : list,   # skills presentes pero a menor nivel
    #   "gaps"                : list,   # skills ausentes o muy por debajo del nivel
    #   "excesos"             : list
    # }

    # ── DECISIÓN DE RUTA ──────────────────────────────────────────────────────
    # Escrito por: decidir
    # Valores: "match" | "gaps" | "over_qualification" | "fuera_de_rubro" | "error"

    ruta : Optional[str]

    # ── INFORMACIÓN DE EMPRESA ────────────────────────────────────────────────
    # Escrito por: buscar_empresa (solo en ruta "match")

    empresa_info : Optional[dict]
    # {
    #   "descripcion" : str,
    #   "cultura"     : str,
    #   "tecnologia"  : str,
    #   "pros"        : list,
    #   "contras"     : list,
    #   "fuentes"     : list
    # }

    # ── OUTPUTS POR RUTA ──────────────────────────────────────────────────────
    # Solo uno de los cuatro se setea según la ruta tomada.

    carta          : Optional[str]   # ruta "match" — texto plano (CLI, copiar/pegar)
    carta_html     : Optional[str]   # ruta "match" — carta + firma HTML (dashboard)
    gaps_analisis  : Optional[dict]  # ruta "gaps"
    over_analisis  : Optional[dict]  # ruta "over_qualification"
    rubro_analisis : Optional[dict]  # ruta "fuera_de_rubro"

    # ── ERRORES ───────────────────────────────────────────────────────────────
    # Cualquier nodo puede escribir estos campos si algo falla.

    error      : Optional[str]   # mensaje de error
    error_nodo : Optional[str]   # nodo que generó el error