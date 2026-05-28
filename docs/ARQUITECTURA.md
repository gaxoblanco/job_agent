# Job Match Agent — Arquitectura
## Gastón Blanco · job_agent

> **Documento vivo.** Se actualiza durante el desarrollo.
> Última actualización: Mayo 2026 — documento inicial, pre-código.

---

## Índice

1. [Visión general](#1-vision-general)
2. [Qué hace que esto sea un Agente](#2-que-hace-que-esto-sea-un-agente)
3. [Flujo completo](#3-flujo-completo)
4. [Nodos del agente](#4-nodos-del-agente)
5. [Herramientas disponibles](#5-herramientas-disponibles)
6. [Lógica de umbrales](#6-logica-de-umbrales)
7. [Responsabilidad de cada archivo](#7-responsabilidad-de-cada-archivo)
8. [Stack tecnológico](#8-stack-tecnologico)
9. [Fuentes de datos](#9-fuentes-de-datos)
10. [Infraestructura](#10-infraestructura)
11. [Puntos de extensión futura](#11-puntos-de-extension-futura)
12. [Historial de decisiones](#12-historial-de-decisiones)

---

## 1. Visión general

Agente que recibe una oferta de trabajo, consulta los CVs del usuario vectorizados
en ChromaDB, evalúa el nivel de match, y actúa de forma diferente según el resultado.

**Objetivo:** automatizar el primer análisis de una oferta — antes de que el usuario
decida si vale la pena postularse.

**Tres salidas posibles:**

| Resultado | Condición | Output |
|---|---|---|
| Match válido | Score entre umbral mínimo y máximo | Análisis + info empresa + carta de motivación |
| Gaps detectados | Score menor al umbral mínimo | Análisis + qué falta cubrir + cómo cerrarlo |
| Over-qualification | Score mayor al umbral máximo | Análisis + por qué el puesto es junior para el perfil |

**Restricciones de hardware:**
- Desarrollo: Docker + GPU local — embeddings y LLM via Ollama
- Producción: Raspberry Pi 4 8GB — LLM via HuggingFace Inference API, embeddings locales
- Inferencia: HuggingFace Inference API (sin GPU en producción)

---

## 2. Qué hace que esto sea un Agente

Un pipeline clásico ejecuta siempre los mismos pasos en el mismo orden.
Un agente decide qué hacer a continuación basándose en el estado actual.

Este sistema tiene los tres ingredientes mínimos de un agente:

**1. Razonamiento sobre el estado**
El LLM evalúa la oferta contra el perfil del usuario y produce un score con justificación.
No es una función de similaridad — es razonamiento sobre fit real.

**2. Selección condicional de herramientas**
La búsqueda web de la empresa NO siempre se ejecuta.
Solo ocurre si el score cae dentro del rango válido.
El agente decide si invocar esa herramienta o no, según el resultado del nodo evaluador.

**3. Loop de ejecución con bifurcación**
El grafo LangGraph tiene aristas condicionales: el nodo de decisión evalúa el score
y enruta hacia uno de tres caminos distintos. Cada camino tiene su propio output.

```
INPUT → evaluar → decidir → (buscar empresa → generar carta)
                          ↘ (explicar gaps)
                          ↘ (explicar over-qualification)
```

---

## 3. Flujo completo

```
INPUT
  ├── texto de la oferta de trabajo
  └── (opcional) URL de la oferta — si se pasa, se hace web fetch primero

         │
         ▼
┌─────────────────────────────┐
│  NODO: parse_oferta         │
│  Extrae estructura de la    │
│  oferta: rol, empresa,      │
│  requisitos, stack, nivel   │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  HERRAMIENTA: RAG CVs       │
│  Recupera chunks relevantes │
│  de data/cv/ en ChromaDB    │
│  Query: rol + requisitos    │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  NODO: evaluar_match        │
│  LLM analiza:               │
│  - Experiencia vs requisitos│
│  - Stack vs tecnologías     │
│  - Nivel vs seniority       │
│  - Gaps o exceso            │
│  Output: score 0-100 +      │
│  justificación estructurada │
└────────────┬────────────────┘
             │
             ▼
┌─────────────────────────────┐
│  NODO: decidir              │
│  Evalúa score vs umbrales   │
│  configurables en .env      │
└──────┬──────────┬───────────┘
       │          │           │
  score <      score en    score >
  MIN_SCORE    rango        MAX_SCORE
       │          │           │
       ▼          ▼           ▼
┌──────────┐ ┌──────────┐ ┌──────────────┐
│  NODO:   │ │HERRAM:   │ │  NODO:       │
│  gaps    │ │web_search│ │  over_qual   │
│          │ │empresa + │ │              │
│Explica   │ │rol       │ │Explica por   │
│qué falta │ └────┬─────┘ │qué el puesto │
│y cómo    │      │       │es junior     │
│cerrarlo  │      ▼       │para el perfil│
└──────────┘ ┌──────────┐ └──────────────┘
             │  NODO:   │
             │  carta   │
             │          │
             │Genera    │
             │carta de  │
             │motivación│
             │con info  │
             │empresa   │
             └──────────┘
                  │
            ──────┴──────
                  │
                  ▼
             OUTPUT FINAL
```

---

## 4. Nodos del agente

Cada nodo es una función Python pura que recibe y devuelve el estado del agente (`AgentState`).

### `parse_oferta`

**Input:** texto crudo de la oferta (y opcionalmente URL)
**Output:** estructura normalizada de la oferta

```python
{
  "rol": str,
  "empresa": str,
  "nivel": str,          # junior | semi | senior | lead
  "requisitos": list,    # habilidades requeridas
  "nice_to_have": list,  # habilidades deseables
  "stack": list,         # tecnologías mencionadas
  "descripcion": str     # texto completo para contexto
}
```

Si se pasa URL, este nodo hace web fetch antes de parsear.

---

### `evaluar_match`

**Input:** oferta parseada + chunks recuperados de ChromaDB
**Output:** evaluación estructurada

```python
{
  "score": int,          # 0-100
  "justificacion": str,  # razonamiento del LLM
  "matches": list,       # qué del perfil cubre los requisitos
  "gaps": list,          # qué falta del perfil
  "excesos": list        # qué tiene el perfil que supera el puesto
}
```

El LLM recibe los chunks del CV y la oferta parseada.
El score no es similaridad semántica — es razonamiento explícito sobre fit profesional.

---

### `decidir`

**Input:** score de `evaluar_match`
**Output:** ruta a seguir — `"match"` | `"gaps"` | `"over_qualification"`

Lógica pura, sin LLM. Compara score contra `MIN_SCORE` y `MAX_SCORE` del `.env`.

---

### `buscar_empresa` (solo en ruta match)

**Input:** nombre de empresa + rol de la oferta
**Output:** info estructurada de la empresa

```python
{
  "descripcion": str,     # qué hace la empresa
  "cultura": str,         # valores, forma de trabajo si se encuentra
  "tecnologia": str,      # stack público si se encuentra
  "pros": list,           # señales positivas encontradas
  "contras": list,        # señales de alerta encontradas
  "fuentes": list         # URLs consultadas
}
```

Usa web search. El LLM sintetiza los resultados en la estructura de arriba.

---

### `generar_carta` (solo en ruta match)

**Input:** oferta + evaluación + info empresa
**Output:** carta de motivación en texto plano

La carta referencia información específica de la empresa (señal de investigación real)
y conecta explícitamente la experiencia del CV con los requisitos del puesto.

---

### `explicar_gaps` (solo en ruta gaps)

**Input:** oferta + evaluación (gaps detectados)
**Output:** análisis de brechas estructurado

```python
{
  "resumen": str,         # por qué no alcanza el umbral
  "gaps_criticos": list,  # requisitos sin cobertura en el CV
  "gaps_parciales": list, # requisitos con cobertura incompleta
  "como_cerrarlos": list  # sugerencias concretas por gap
}
```

---

### `explicar_over_qualification` (solo en ruta over_qual)

**Input:** oferta + evaluación (excesos detectados)
**Output:** análisis de sobre-calificación

```python
{
  "resumen": str,           # por qué supera el puesto
  "excesos_criticos": list, # áreas donde el perfil excede claramente
  "riesgos": list,          # por qué postularse igual podría no funcionar
  "excepciones": str        # cuándo podría tener sentido igual
}
```

---

## 5. Herramientas disponibles

Las herramientas son funciones que el agente puede invocar. En este sistema,
la invocación no es libre — cada herramienta se llama desde un nodo específico.
Esto es intencional: el agente decide *qué camino tomar*, pero dentro de cada
camino el flujo es determinístico.

| Herramienta | Nodo que la usa | Descripción |
|---|---|---|
| `rag_cv` | `evaluar_match` | Recupera chunks relevantes del CV desde ChromaDB |
| `web_fetch_oferta` | `parse_oferta` | Fetch del HTML de la URL de la oferta (si se pasa) |
| `web_search_empresa` | `buscar_empresa` | Búsqueda web sobre la empresa y el rol |

### `rag_cv`

- Fuente: ChromaDB, colección `job_agent_cv`
- Embeddings: `nomic-embed-text` via Ollama (igual que el RAG original)
- Retrieval: MMR, k=6, fetch_k=20, lambda=0.7
- Query enriquecida: `{rol} {requisitos} experiencia` — fuerza recuperación de chunks relevantes

### `web_fetch_oferta`

- Usa `httpx` para hacer GET de la URL
- Extrae texto limpio con `beautifulsoup4`
- Fallback: si falla el fetch, el nodo usa el texto crudo pasado por input

### `web_search_empresa`

- Provider: DuckDuckGo Search (sin API key, liviano, funciona en Raspberry Pi)
- Fallback: Tavily API si DuckDuckGo falla o devuelve menos de 3 resultados
- Se hacen dos búsquedas: `"{empresa}"` y `"{empresa} {rol} reviews cultura`"
- El LLM sintetiza los resultados — no se devuelven URLs crudas al usuario

---

## 6. Lógica de umbrales

Los umbrales son configurables en `.env` — no hardcodeados.

```env
# Umbral mínimo para considerar el match válido
MIN_SCORE=60

# Umbral máximo — sobre esto se considera over-qualification
MAX_SCORE=90
```

**Interpretación de rangos:**

| Rango | Interpretación | Acción del agente |
|---|---|---|
| 0 – 59 | El perfil no cubre los requisitos mínimos | Explica gaps + cómo cerrarlos |
| 60 – 90 | Match válido — vale la pena postularse | Busca empresa + genera carta |
| 91 – 100 | El perfil supera claramente el puesto | Explica sobre-calificación |

**Por qué 60 y 90 como defaults:**
- `MIN_SCORE=60`: evita postulaciones donde más de 40% de los requisitos no tienen cobertura
- `MAX_SCORE=90`: un score de 90+ generalmente indica que el rol no ofrece crecimiento real

Ambos valores son subjetivos y deben ajustarse según el contexto del usuario.

---

## 7. Responsabilidad de cada archivo

```
app/
├── config.py          — Variables de entorno centralizadas.
│                        MIN_SCORE, MAX_SCORE, providers, ChromaDB, Ollama,
│                        GitHub, HuggingFace.
│
├── main.py            — FastAPI. Endpoint POST /analyze.
│                        Recibe oferta (texto o URL), devuelve output estructurado.
│                        GET /health para healthcheck del contenedor.
│
├── agent.py           — Grafo LangGraph.
│                        Define nodos, aristas condicionales y estado del agente.
│                        Punto de entrada: función analyze(oferta_text, oferta_url).
│
├── nodes/
│   ├── parse_oferta.py            — Extrae estructura de la oferta.
│   │                                Detecta idioma, sector, stack_requerido, beneficios.
│   ├── evaluar_match.py           — Score + justificación via LLM + RAG.
│   │                                Detecta fuera_de_rubro.
│   ├── decidir.py                 — Lógica de umbrales, sin LLM.
│   │                                fuera_de_rubro tiene prioridad sobre score.
│   ├── buscar_empresa.py          — Web search + síntesis de empresa.
│   ├── generar_carta.py           — Genera carta en el idioma de la oferta.
│   ├── explicar_gaps.py           — Análisis de brechas.
│   ├── explicar_over_qual.py      — Análisis de sobre-calificación.
│   └── explicar_fuera_de_rubro.py — Explica desajuste de sector/rubro.
│
└── state.py           — Definición de AgentState (TypedDict).
                         Es el contrato de datos entre nodos.

connectors/
├── rag_cv.py          — Retrieval de ChromaDB.
│                        Embeddings Ollama, MMR, colección job_agent_cv.
│
├── github_connector.py — Fetch de repos starred/pinneados via API GitHub.
│                         Fallback a repos pinneados si starred no disponible.
│                         Omite silenciosamente si GITHUB_TOKEN no está configurado.
│
├── huggingface_connector.py — Fetch de modelos y spaces via API HuggingFace.
│                              No requiere token para perfiles públicos.
│                              Omite silenciosamente si HF_USERNAME no está configurado.
│
└── web_search.py      — DuckDuckGo con fallback a Tavily.
                         Retorna lista de resultados estructurados.

scripts/
├── ingest.py          — Ingesta incremental de todas las fuentes persistidas:
│                        data/cv/ (PDF + Markdown), GitHub, HuggingFace.
│                        Hash MD5 para CV, updated_at para GitHub.
│
├── check_chroma.py    — Lista fuentes y chunks por tipo en ChromaDB.
│                        Útil para verificar ingesta correcta.
│
└── chat.py            — CLI para testear el agente de forma interactiva.

data/
└── cv/                — CVs del usuario en PDF o Markdown.
                         Solo esta carpeta. GitHub y HF se traen via API.

docker/
├── Dockerfile         — Imagen de la API.
└── docker-compose.yml — Tres servicios: api, chroma, ollama.

docs/                  — Documentación técnica (este directorio).

tests/
├── test_nodes.py      — Tests unitarios por nodo (sin LLM — mocks).
├── test_agent.py      — Tests de integración del grafo completo.
└── test_ingest.py     — Tests de ingesta: PDF, Markdown, GitHub, HuggingFace.
```

---

## 8. Stack tecnológico

| Componente | Tecnología | Razón |
|---|---|---|
| Lenguaje | Python 3.11 | Mismo que rag_bot — consistencia |
| API | FastAPI + Uvicorn | Mismo que rag_bot |
| Orquestación agente | LangGraph 0.2.x | Grafo de nodos con aristas condicionales — nativo en LangChain |
| Vector DB | ChromaDB | Mismo que rag_bot — reusar infraestructura |
| Embeddings | nomic-embed-text via Ollama | Sin costo, local, funciona en Raspberry Pi |
| LLM (producción) | Llama 3.1 8B via HuggingFace Inference API | Sin GPU en Raspberry Pi |
| LLM (desarrollo) | llama3.1:8b via Ollama | GPU local disponible |
| Ingesta PDF | pdfplumber | Mejor extracción de texto que pypdf en CVs con tablas |
| Ingesta Markdown | lectura directa | Fallback cuando el PDF no es procesable |
| GitHub repos | PyGithub | Fetch de repos starred/pinneados via API REST |
| HuggingFace profile | huggingface_hub | Fetch de modelos y spaces públicos |
| Web search | duckduckgo-search | Sin API key, liviano, funciona en Pi |
| Web search fallback | Tavily API | Resultados más ricos cuando DuckDuckGo no alcanza |
| Web fetch | httpx + beautifulsoup4 | Fetch de URL de oferta |
| Infra | Docker + Docker Compose | Mismo que rag_bot |

---

## 9. Fuentes de datos

Este proyecto tiene tres fuentes de datos propias del usuario.

### `data/cv/` — CVs en PDF o Markdown

```
data/cv/
├── cv_2024.pdf
├── cv_en.pdf          # versión en inglés si existe
├── cv_2024.md         # alternativa Markdown si el PDF no es procesable
└── *.(pdf|md)
```

PDF es el formato preferido. Markdown es el fallback cuando pdfplumber no puede
extraer texto (CV escaneado o layout muy complejo).

### GitHub — repos starred o pinneados

Se conecta via API GitHub con `GITHUB_TOKEN` y `GITHUB_USERNAME`.
Se priorizan repos que el usuario marcó con estrella.
Si no hay repos starred disponibles, se usan los pinneados.
Si el token no está configurado, la fuente se omite silenciosamente.

### HuggingFace — modelos y spaces

Se conecta via API pública con `HF_USERNAME` (sin token para perfiles públicos).
Se traen modelos y spaces publicados por el usuario.
Si el usuario no tiene modelos ni spaces públicos, la fuente se omite.

### Oferta de trabajo — input en runtime

La oferta no se persiste. Se pasa como texto o URL en cada request.

### Empresa — búsqueda en runtime

Se busca solo cuando el score está en rango y `fuera_de_rubro=False`.
No se cachea entre requests.

Ver `docs/FUENTES.md` para detalle completo de cada fuente.

---

## 10. Infraestructura

Tres contenedores Docker, idénticos al rag_bot en estructura:

```
┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
│  job-agent-api  │   │  job-agent-     │   │  job-agent-     │
│  FastAPI        │──▶│  chroma         │   │  ollama         │
│  puerto 8080    │   │  ChromaDB       │──▶│  embeddings     │
│                 │   │  puerto 8000    │   │  puerto 11434   │
└─────────────────┘   └─────────────────┘   └─────────────────┘
```

**Desarrollo (con GPU):**
- `MODEL_PROVIDER=ollama` — LLM corre local en el contenedor Ollama
- GPU disponible para inferencia rápida durante desarrollo y tests RAGAS

**Producción (Raspberry Pi 8GB):**
- `MODEL_PROVIDER=huggingface` — LLM via HF Inference API
- Ollama solo sirve embeddings (nomic-embed-text no necesita GPU)
- RAM: ChromaDB ~200MB + API ~150MB + Ollama embeddings ~500MB = ~850MB — entra en 8GB

---

## 11. Puntos de extensión futura

| Extensión | Estado | Notas |
|---|---|---|
| Historial de análisis (SQLite) | ⏳ Pendiente | Guardar oferta + resultado para comparar postulaciones |
| Input por URL directo (LinkedIn, InfoJobs) | ⏳ Pendiente | Requiere manejo de JS rendering — Playwright |
| Score con explicación por categoría | ⏳ Pendiente | Score separado por stack / experiencia / seniority |
| Evaluación RAGAS del retrieval de CVs | ⏳ Pendiente | Golden dataset de queries sobre el CV |
| Cache de empresa en SQLite (TTL 7 días) | ⏳ Pendiente | Para ahorrar requests en Raspberry Pi |
| Dashboard web | ❌ Descartado | Este agente es una herramienta personal — CLI es suficiente |
| Soporte multi-idioma en carta (ES/EN) | ✅ Incluido | El idioma se detecta en parse_oferta y se propaga a todos los nodos |

---

## 12. Historial de decisiones

| Decisión | Alternativa descartada | Razón |
|---|---|---|
| LangGraph como orquestador | LangChain AgentExecutor | LangGraph permite grafo explícito con aristas condicionales — el flujo bifurcado es ciudadano de primera clase |
| LangGraph | Implementar el loop a mano | LangGraph ya tiene el loop, el estado compartido y el manejo de errores — no reinventar |
| Nodos separados por responsabilidad | Un único nodo LLM con prompt largo | Cada nodo es testeable de forma aislada — el nodo `decidir` no necesita LLM |
| `decidir` sin LLM | LLM decide el umbral | La lógica de umbrales es determinística — no hay razón para gastar tokens en una comparación de números |
| `fuera_de_rubro` en `evaluar_match` | Nodo separado de detección de sector | El LLM que evalúa el match tiene todo el contexto — es la misma llamada, no un paso extra |
| `fuera_de_rubro` con prioridad sobre score | Calcular score aunque sea fuera de rubro | No tiene sentido computar un score cuando la empresa no pertenece al sector — evita scores engañosos |
| Idioma detectado en `parse_oferta` | Inferirlo en cada nodo | Una sola detección propagada a todos los nodos — predecible y consistente |
| `stack_requerido` y `stack_deseable` separados | Un solo campo `stack` | No cubrir stack requerido es un gap; no cubrir stack deseable no lo es |
| Campo `beneficios` en oferta | Ignorar lo que ofrece la empresa | Enriquece la carta y el análisis — equity, remote-first, capacitación son datos relevantes |
| CV en PDF como preferido, Markdown como fallback | Solo PDF | CVs escaneados o con layouts complejos no son procesables por pdfplumber |
| GitHub repos starred como prioridad | Todos los repos públicos | Los repos starred son los que el usuario considera representativos — señal de calidad |
| HuggingFace modelos y spaces | Solo CV | El CV puede estar acotado — los modelos y spaces publicados son evidencia concreta de trabajo real |
| GitHub y HF se omiten silenciosamente si no están configurados | Error si falta config | Son fuentes opcionales — el agente debe funcionar solo con CVs |
| pdfplumber para PDFs | pypdf | pdfplumber mantiene mejor el layout de CVs con tablas y columnas |
| DuckDuckGo + fallback Tavily | Solo Tavily | DuckDuckGo no requiere API key — funciona sin configuración extra en Raspberry Pi |
| Score 0-100 numérico | Score cualitativo (alto/medio/bajo) | Numérico permite umbrales configurables sin reescribir lógica |
| Umbrales en `.env` | Umbrales hardcodeados | El usuario puede ajustar sin tocar código |
| Solo `data/cv/` como fuente local | Reusar toda la knowledge base del rag_bot | Este agente tiene un objetivo diferente — mezclar perfil narrativo con CV técnico contamina el retrieval |
| Una colección ChromaDB separada (`job_agent_cv`) | Compartir colección con rag_bot | Independencia de datos — el rag_bot puede seguir funcionando en paralelo |
