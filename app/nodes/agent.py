# app/agent.py
# job_agent — grafo LangGraph que conecta todos los nodos.
# Ver docs/AGENTE.md sección 3 para el diagrama completo.

from langgraph.graph import StateGraph, END

from app.state import AgentState
from app.nodes.parse_oferta            import parse_oferta
from app.nodes.evaluar_match           import evaluar_match
from app.nodes.decidir                 import decidir
from app.nodes.buscar_empresa          import buscar_empresa
from app.nodes.generar_carta           import generar_carta
from app.nodes.explicar_gaps           import explicar_gaps
from app.nodes.explicar_over_qual      import explicar_over_qual
from app.nodes.explicar_fuera_de_rubro import explicar_fuera_de_rubro


def _routing(state: AgentState) -> str:
    """
    Lee state["ruta"] seteado por el nodo decidir y retorna el nodo destino.
    Si la ruta es desconocida o hay error upstream, termina en END.
    """
    ruta = state.get("ruta", "error")
    rutas_validas = {"match", "gaps", "over_qualification", "fuera_de_rubro"}

    if ruta not in rutas_validas:
        # Cualquier error upstream ya tiene "ruta": "error"
        return "error"

    return ruta


def build_graph() -> StateGraph:
    """
    Construye y compila el grafo del agente.
    Se llama una vez al arrancar la API — el resultado se cachea en main.py.
    """
    grafo = StateGraph(AgentState)

    # ── Registrar nodos ───────────────────────────────────────────────────────
    grafo.add_node("parse_oferta",            parse_oferta)
    grafo.add_node("evaluar_match",           evaluar_match)
    grafo.add_node("decidir",                 decidir)
    grafo.add_node("buscar_empresa",          buscar_empresa)
    grafo.add_node("generar_carta",           generar_carta)
    grafo.add_node("explicar_gaps",           explicar_gaps)
    grafo.add_node("explicar_over_qual",      explicar_over_qual)
    grafo.add_node("explicar_fuera_de_rubro", explicar_fuera_de_rubro)

    # ── Aristas fijas ─────────────────────────────────────────────────────────
    grafo.set_entry_point("parse_oferta")
    grafo.add_edge("parse_oferta",            "evaluar_match")
    grafo.add_edge("evaluar_match",           "decidir")
    grafo.add_edge("buscar_empresa",          "generar_carta")
    grafo.add_edge("generar_carta",           END)
    grafo.add_edge("explicar_gaps",           END)
    grafo.add_edge("explicar_over_qual",      END)
    grafo.add_edge("explicar_fuera_de_rubro", END)

    # ── Arista condicional desde decidir ──────────────────────────────────────
    grafo.add_conditional_edges(
        "decidir",
        _routing,
        {
            "match"             : "buscar_empresa",
            "gaps"              : "explicar_gaps",
            "over_qualification": "explicar_over_qual",
            "fuera_de_rubro"    : "explicar_fuera_de_rubro",
            "error"             : END,
        }
    )

    return grafo.compile()


# ── Singleton — se inicializa una vez al importar ─────────────────────────────
# main.py importa `graph` directamente.

graph = build_graph()
