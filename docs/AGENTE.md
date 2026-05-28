# Job Match Agent — Diseño del Agente
## Gastón Blanco · job_agent

> **Documento vivo.** Se actualiza cuando cambia el grafo, el estado o los nodos.
> Última actualización: Mayo 2026 — documento inicial, pre-código.

---

## Índice

1. [Por qué LangGraph](#1-por-que-langgraph)
2. [AgentState — el contrato de datos](#2-agentstate-el-contrato-de-datos)
3. [Grafo completo](#3-grafo-completo)
4. [Aristas condicionales](#4-aristas-condicionales)
5. [Ciclo de vida de un request](#5-ciclo-de-vida-de-un-request)
6. [Manejo de errores](#6-manejo-de-errores)
7. [Cómo testear el agente](#7-como-testear-el-agente)
8. [Decisiones de diseño](#8-decisiones-de-diseno)

---

## 1. Por qué LangGraph

### El problema con LangChain clásico

El rag_bot usa `LangChain` con un pipeline lineal:
`retrieval → prompt → LLM → guardia de salida`

Ese flujo siempre ejecuta los mismos pasos en el mismo orden.
Funciona bien para RAG conversacional — cada pregunta sigue el mismo camino.

Este agente necesita algo diferente:
el camino que recorre **depende del resultado de un nodo anterior**.

```
# Pipeline lineal — siempre igual
paso_1 → paso_2 → paso_3 → output

# Agente con bifurcación — el camino depende del estado
paso_1 → paso_2 → decidir ┬→ camino_A → output_A
                           ├→ camino_B → output_B
                           └→ camino_C → output_C
```

### Por qué LangGraph y no implementar el loop a mano

Implementar el grafo a mano significa manejar:
- Estado compartido entre nodos (quién escribe qué, cuándo)
- Propagación de errores entre pasos
- Trazabilidad de qué nodo ejecutó qué

LangGraph resuelve los tres. El código de cada nodo solo tiene que:
1. Leer del estado lo que necesita
2. Hacer su trabajo
3. Escribir al estado lo que produce

El loop, el enrutamiento y el estado compartido los maneja LangGraph.

### Por qué no LangChain AgentExecutor

`AgentExecutor` le da al LLM la lista de herramientas y deja que el LLM
decida cuáles usar y en qué orden — útil para agentes exploratorios.

Este agente tiene un flujo con lógica de negocio explícita:
- Los umbrales son números configurables, no una decisión del LLM
- La búsqueda de empresa solo se hace si el score está en rango — no antes
- Cada salida tiene una estructura diferente según el resultado

Dejar que el LLM decida el flujo introduciría variabilidad no deseable.
El grafo explícito de LangGraph es más predecible y testeable.

---

## 2. AgentState — el contrato de datos

`AgentState` es un `TypedDict` que define todos los campos que pueden existir
en el estado del agente. Es el contrato entre nodos: cada nodo lee campos
del estado y escribe campos al estado.

```python
# app/state.py

from typing import TypedDict, Optional

class AgentState(TypedDict):

    # ── INPUT ─────────────────────────────────────────────────────────────────
    # Seteados al inicio del grafo, antes de entrar al primer nodo.

    oferta_texto  : str                    # texto crudo de la oferta
    oferta_url    : Optional[str]          # URL de la oferta (puede ser None)

    # ── OFERTA PARSEADA ───────────────────────────────────────────────────────
    # Seteado por: nodo parse_oferta

    oferta        : Optional[dict]         # estructura extraída de la oferta
    # {
    #   "rol": str,
    #   "empresa": str,
    #   "sector": str,          # rubro/industria de la empresa (tech, fintech, salud, etc.)
    #                           # "desconocido" si no se puede inferir
    #   "nivel": str,           # "junior" | "semi-senior" | "senior" | "lead" | "desconocido"
    #   "idioma": str,          # "es" | "en" | "pt" — idioma detectado de la oferta
    #                           # la carta y los outputs se generan en este mismo idioma
    #   "stack_requerido": list,  # tecnologías explícitamente requeridas
    #   "stack_deseable": list,   # tecnologías mencionadas como nice-to-have
    #   "requisitos": list,     # habilidades requeridas (hard + soft skills)
    #   "nice_to_have": list,   # habilidades deseables no técnicas
    #   "beneficios": list,     # lo que ofrece la empresa: sueldo, equity, flex, etc.
    #                           # lista vacía si la oferta no lo menciona
    #   "modalidad": str,       # "remoto" | "presencial" | "híbrido" | "desconocido"
    #   "descripcion": str      # resumen de 2-3 oraciones de qué hace el rol
    # }

    # ── RETRIEVAL ─────────────────────────────────────────────────────────────
    # Seteado por: nodo evaluar_match (antes de llamar al LLM)

    chunks_cv     : Optional[list]         # chunks recuperados de ChromaDB
    # [{
    #   "texto": str,
    #   "metadata": {"tipo", "fuente", "pagina", "chunk"}
    # }]

    # ── EVALUACIÓN ────────────────────────────────────────────────────────────
    # Seteado por: nodo evaluar_match

    evaluacion    : Optional[dict]         # resultado del análisis de match
    # {
    #   "score": int,               # 0-100 — solo tiene sentido si fuera_de_rubro=False
    #   "fuera_de_rubro": bool,     # True si la empresa no pertenece al sector del perfil
    #   "razon_fuera_de_rubro": str,# explicación si fuera_de_rubro=True, None si False
    #   "justificacion": str,       # razonamiento del match (ignorado si fuera_de_rubro)
    #   "matches": list,            # qué del perfil cubre los requisitos
    #   "gaps": list,               # qué falta del perfil
    #   "excesos": list             # qué tiene el perfil que supera el puesto
    # }

    # ── DECISIÓN DE RUTA ──────────────────────────────────────────────────────
    # Seteado por: nodo decidir
    # Valores posibles: "match" | "gaps" | "over_qualification" | "fuera_de_rubro" | "error"

    ruta          : Optional[str]

    # ── INFORMACIÓN DE EMPRESA ────────────────────────────────────────────────
    # Seteado por: nodo buscar_empresa (solo en ruta "match")

    empresa_info  : Optional[dict]
    # {
    #   "descripcion": str,
    #   "cultura": str,
    #   "tecnologia": str,
    #   "pros": list,
    #   "contras": list,
    #   "fuentes": list
    # }

    # ── OUTPUTS POR RUTA ──────────────────────────────────────────────────────
    # Solo uno de los cuatro se setea, según la ruta tomada.

    carta            : Optional[str]   # ruta "match" — carta de motivación
    gaps_analisis    : Optional[dict]  # ruta "gaps" — análisis de brechas
    over_analisis    : Optional[dict]  # ruta "over_qualification"
    rubro_analisis   : Optional[dict]  # ruta "fuera_de_rubro" — empresa no pertenece al sector

    # ── ERRORES ───────────────────────────────────────────────────────────────
    # Seteado por cualquier nodo que falle.

    error         : Optional[str]          # mensaje de error si algo salió mal
    error_nodo    : Optional[str]          # qué nodo generó el error
```

### Reglas de escritura al estado

Cada nodo solo escribe los campos que le corresponden.
Nunca se sobreescribe un campo que otro nodo ya escribió
(excepto `error` y `error_nodo` — cualquier nodo puede setearlos).

**Idioma:** el campo `oferta["idioma"]` se detecta en `parse_oferta` y todos
los nodos posteriores que generan texto (carta, gaps, over_qual, rubro) deben
responder en ese mismo idioma. El LLM recibe el idioma como instrucción explícita
en el prompt — no se asume español por defecto.

| Nodo | Lee | Escribe |
|---|---|---|
| `parse_oferta` | `oferta_texto`, `oferta_url` | `oferta` (incluye `idioma`, `sector`, `stack_requerido`, `beneficios`) |
| `evaluar_match` | `oferta` | `chunks_cv`, `evaluacion` (incluye `fuera_de_rubro`) |
| `decidir` | `evaluacion` | `ruta` |
| `buscar_empresa` | `oferta` | `empresa_info` |
| `generar_carta` | `oferta`, `evaluacion`, `empresa_info` | `carta` |
| `explicar_gaps` | `oferta`, `evaluacion` | `gaps_analisis` |
| `explicar_over_qual` | `oferta`, `evaluacion` | `over_analisis` |
| `explicar_fuera_de_rubro` | `oferta`, `evaluacion` | `rubro_analisis` |

---

## 3. Grafo completo

```python
# app/agent.py — estructura del grafo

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

def build_graph() -> StateGraph:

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

    # ── Arista condicional ────────────────────────────────────────────────────
    grafo.add_conditional_edges(
        "decidir",
        routing_function,
        {
            "match"             : "buscar_empresa",
            "gaps"              : "explicar_gaps",
            "over_qualification": "explicar_over_qual",
            "fuera_de_rubro"    : "explicar_fuera_de_rubro",
            "error"             : END,
        }
    )

    return grafo.compile()
```

### Visualización del grafo

```
[START]
   │
   ▼
parse_oferta
   │
   ▼
evaluar_match
   │
   ▼
decidir ──────────────────────────────────────────────┐
   │ ruta="match"  ruta="gaps"  ruta="over_qual"      │ ruta="fuera_de_rubro"
   ▼                  │               │               ▼
buscar_empresa        │               │    explicar_fuera_de_rubro
   │                  │               │               │
   ▼                  ▼               ▼               ▼
generar_carta   explicar_gaps  explicar_over_qual    [END]
   │                  │               │
   ▼                  ▼               ▼
[END]              [END]           [END]
```

Si `ruta="error"` en cualquier punto, el grafo termina en `END`
con el campo `error` del estado seteado.

---

## 4. Aristas condicionales

La función de routing es pura — sin LLM, sin side effects.
Solo lee `state["ruta"]` y retorna el nombre del nodo destino.

```python
# app/agent.py

def routing_function(state: AgentState) -> str:
    """
    Lee la ruta seteada por el nodo 'decidir' y retorna
    el nombre del nodo al que debe ir el grafo.

    Valores posibles:
        "match"              → buscar_empresa
        "gaps"               → explicar_gaps
        "over_qualification" → explicar_over_qual
        "fuera_de_rubro"     → explicar_fuera_de_rubro
        "error"              → END (cualquier fallo upstream)
    """
    ruta = state.get("ruta", "error")

    if ruta not in ("match", "gaps", "over_qualification", "fuera_de_rubro"):
        return "error"

    return ruta
```

### Nodo `decidir` — lógica de umbrales

`fuera_de_rubro` tiene prioridad sobre el score numérico.
Si el LLM marcó `fuera_de_rubro=True` en la evaluación, el score no importa
— no tiene sentido aplicar umbrales cuando la empresa ni pertenece al sector.

```python
# app/nodes/decidir.py

import os
from app.state import AgentState

MIN_SCORE = int(os.getenv("MIN_SCORE", "60"))
MAX_SCORE = int(os.getenv("MAX_SCORE", "90"))

def decidir(state: AgentState) -> dict:
    """
    Evalúa la evaluación y setea la ruta.
    Sin LLM — lógica determinística pura.

    Orden de prioridad:
        1. fuera_de_rubro — si True, no aplica umbral, se explica el desajuste de sector
        2. score < MIN_SCORE → gaps
        3. score > MAX_SCORE → over_qualification
        4. score en rango   → match
    """
    evaluacion = state.get("evaluacion")

    if not evaluacion or "score" not in evaluacion:
        return {"ruta": "error", "error": "evaluacion ausente o sin score",
                "error_nodo": "decidir"}

    # Prioridad 1: verificar si la empresa está fuera del rubro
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

    print(f"[decidir] score={score} → ruta={ruta} "
          f"(MIN={MIN_SCORE}, MAX={MAX_SCORE})")

    return {"ruta": ruta}
```

---

## 5. Ciclo de vida de un request

### Estado inicial

Cuando llega un request a `POST /analyze`, se construye el estado inicial
y se invoca el grafo:

```python
# app/main.py

resultado = graph.invoke({
    "oferta_texto" : request.oferta_texto,
    "oferta_url"   : request.oferta_url,
    # Todos los demás campos arrancan como None — LangGraph los inicializa.
})
```

### Estado al terminar

Al llegar a `END`, el estado tiene todos los campos seteados por los nodos
que ejecutaron. El endpoint lee solo los campos relevantes para construir
la respuesta:

```python
# app/main.py — construcción del output

{
    "score"        : resultado["evaluacion"]["score"],
    "ruta"         : resultado["ruta"],
    "idioma"       : resultado["oferta"]["idioma"],
    "justificacion": resultado["evaluacion"]["justificacion"],

    # Solo uno de los cuatro estará presente según la ruta:
    "carta"          : resultado.get("carta"),
    "gaps_analisis"  : resultado.get("gaps_analisis"),
    "over_analisis"  : resultado.get("over_analisis"),
    "rubro_analisis" : resultado.get("rubro_analisis"),

    # Empresa info — solo si ruta fue "match":
    "empresa_info" : resultado.get("empresa_info"),

    # Error — None si todo salió bien:
    "error"        : resultado.get("error"),
}
```

---

## 6. Manejo de errores

### Principio

Ningún nodo lanza excepción al grafo.
Si algo falla, el nodo escribe `error` y `error_nodo` al estado
y retorna el estado parcial. El grafo termina en `END` por la ruta `"error"`.

```python
# Patrón de manejo de errores en cada nodo

def mi_nodo(state: AgentState) -> dict:
    try:
        # ... lógica del nodo
        return {"campo_que_escribe": resultado}

    except Exception as e:
        print(f"[mi_nodo] Error: {e}")
        return {
            "error"      : str(e),
            "error_nodo" : "mi_nodo",
            "ruta"       : "error"    # fuerza salida al terminar
        }
```

### Errores esperados y cómo se manejan

| Nodo | Error posible | Comportamiento |
|---|---|---|
| `parse_oferta` | Fetch de URL falla | Fallback a `oferta_texto` — no es error fatal |
| `parse_oferta` | LLM no puede parsear la oferta | Setea `error`, termina |
| `parse_oferta` | Idioma no reconocido | Defaultea a `"es"` — no es error fatal |
| `evaluar_match` | ChromaDB no responde | Setea `error`, termina |
| `evaluar_match` | LLM no devuelve score numérico | Setea `error`, termina |
| `evaluar_match` | LLM detecta `fuera_de_rubro` sin razon | `razon_fuera_de_rubro` queda como string vacío — no es error fatal |
| `buscar_empresa` | DuckDuckGo y Tavily fallan | `empresa_info` con campos vacíos — la carta se genera igual con menos contexto |
| `generar_carta` | LLM falla | Setea `error`, termina |

### Por qué `buscar_empresa` no es error fatal

Si la búsqueda web falla, el agente todavía puede generar una carta.
La carta tendrá menos contexto de la empresa, pero es mejor que devolver
un error al usuario cuando el análisis de match ya se completó.

El nodo `buscar_empresa` devuelve un `empresa_info` con campos vacíos
o con strings indicando que no se encontró información.
El nodo `generar_carta` maneja ese caso en su prompt.

---

## 7. Cómo testear el agente

### Tests unitarios por nodo — `tests/test_nodes.py`

Cada nodo se testea de forma aislada pasando un estado fabricado.
El LLM se mockea — los tests no hacen llamadas reales.

```python
# Ejemplo: testear nodo decidir
def test_decidir_ruta_match():
    state = {"evaluacion": {"score": 75, "fuera_de_rubro": False}}
    resultado = decidir(state)
    assert resultado["ruta"] == "match"

def test_decidir_ruta_gaps():
    state = {"evaluacion": {"score": 45, "fuera_de_rubro": False}}
    resultado = decidir(state)
    assert resultado["ruta"] == "gaps"

def test_decidir_fuera_de_rubro_tiene_prioridad():
    # score en rango válido pero fuera_de_rubro=True — debe ganar fuera_de_rubro
    state = {"evaluacion": {"score": 75, "fuera_de_rubro": True}}
    resultado = decidir(state)
    assert resultado["ruta"] == "fuera_de_rubro"

def test_decidir_sin_evaluacion():
    state = {}
    resultado = decidir(state)
    assert resultado["ruta"] == "error"
    assert "error" in resultado
```

El nodo `decidir` es el más crítico de testear — es determinístico,
sin LLM, y es el que bifurca todo el comportamiento del agente.

### Tests de integración del grafo — `tests/test_agent.py`

Testean el grafo completo con LLM mockeado.
Verifican que el estado final tenga los campos correctos según la ruta.

```python
# Ejemplo: testear ruta completa "match"
def test_grafo_ruta_match(mock_llm, mock_chromadb, mock_websearch):
    resultado = graph.invoke({
        "oferta_texto": "Senior Python Developer...",
        "oferta_url": None
    })
    assert resultado["ruta"] == "match"
    assert resultado["carta"] is not None
    assert resultado["gaps_analisis"] is None
    assert resultado["empresa_info"] is not None
```

### Testear con la CLI — `scripts/chat.py`

Para testear manualmente sin levantar la API:

```bash
docker compose -f docker/docker-compose.yml exec api python scripts/chat.py
```

Permite pegar una oferta directamente en la terminal y ver el output completo
del agente, incluyendo el score, la ruta tomada y el output final.

---

## 8. Decisiones de diseño

| Decisión | Alternativa descartada | Razón |
|---|---|---|
| Grafo explícito con aristas condicionales | Dejar que el LLM decida el flujo | Los umbrales son lógica de negocio — no deben depender del LLM |
| Nodo `decidir` sin LLM | LLM evalúa si postularse | Una comparación numérica no justifica gastar tokens |
| `fuera_de_rubro` en evaluación, no en decidir | Nodo separado que detecta rubro | El LLM que evalúa el match tiene todo el contexto para detectar el sector — es la misma llamada |
| `fuera_de_rubro` tiene prioridad sobre score | Calcular score igual y luego ignorarlo | No tiene sentido computar un score 0-100 cuando la empresa ni aplica — ahorra tokens y evita scores engañosos |
| Idioma detectado en `parse_oferta` | Inferirlo en cada nodo | Detectar una sola vez y propagar es más predecible — todos los nodos usan el mismo idioma |
| Outputs separados: `stack_requerido` y `stack_deseable` | Un solo campo `stack` | La distinción importa en el matching: no cubrir stack requerido es un gap; no cubrir stack deseable no lo es |
| Campo `beneficios` en oferta | Ignorar lo que ofrece la empresa | Relevante para la carta y para el análisis — una oferta con equity o remote-first es contexto valioso |
| `AgentState` como `TypedDict` | Dict sin tipo | Errores de campo se detectan en desarrollo, no en producción |
| Nodos en archivos separados (`nodes/`) | Todo en `agent.py` | Cada nodo es testeable e importable de forma aislada |
| Errores en estado, no en excepciones | Raise exceptions | LangGraph puede capturar el estado parcial — el usuario recibe info útil en lugar de un 500 |
| `buscar_empresa` falla sin ser error fatal | Tratar fallo de web search como error | El análisis de match ya está completo — no tiene sentido descartar todo por un fallo de red |
| Output estructurado por ruta | Output único con campos opcionales | Cada ruta tiene semántica diferente — mezclarlas en un solo objeto es confuso para el consumidor de la API |
