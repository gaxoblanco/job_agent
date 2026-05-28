# app/nodes/decidir.py
# job_agent — nodo de decisión de ruta.
# Lógica determinística pura, sin LLM.
# fuera_de_rubro tiene prioridad sobre el score numérico.
# Ver docs/AGENTE.md sección 4.

from app.state import AgentState
from app.config import MIN_SCORE, MAX_SCORE


def decidir(state: AgentState) -> dict:
    """
    Lee evaluacion del estado y setea la ruta.

    Orden de prioridad:
        1. evaluacion ausente o sin score → "error"
        2. fuera_de_rubro=True           → "fuera_de_rubro" (ignora el score)
        3. score < MIN_SCORE             → "gaps"
        4. score > MAX_SCORE             → "over_qualification"
        5. score en rango                → "match"
    """
    evaluacion = state.get("evaluacion")

    if not evaluacion or "score" not in evaluacion:
        return {
            "ruta"       : "error",
            "error"      : "evaluacion ausente o sin campo 'score'",
            "error_nodo" : "decidir",
        }

    # Prioridad 1: fuera del rubro — el score no aplica
    if evaluacion.get("fuera_de_rubro", False):
        print(f"[decidir] fuera_de_rubro=True → ruta=fuera_de_rubro")
        return {"ruta": "fuera_de_rubro"}

    # Prioridad 2-4: evaluar score
    score = evaluacion["score"]

    if score < MIN_SCORE:
        ruta = "gaps"
    elif score > MAX_SCORE:
        ruta = "over_qualification"
    else:
        ruta = "match"

    print(f"[decidir] score={score} → ruta={ruta} (MIN={MIN_SCORE}, MAX={MAX_SCORE})")
    return {"ruta": ruta}
