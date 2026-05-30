# job_agent

**Agente de matching laboral** que analiza ofertas de trabajo contra tu CV, GitHub y HuggingFace — y genera una carta de motivación si el score es válido.

Construido con LangGraph, LangChain, ChromaDB y llama3.1:8b. La infraestructura corre en Docker; la inferencia LLM via HuggingFace Inference API (o Ollama local en desarrollo con GPU).

---

## Demo

```
[parse_oferta]  rol='AI Forward Engineer' empresa='CRESTEGY' idioma=es nivel=senior
[evaluar_match] score=85 fuera_de_rubro=False matches=4 parciales=2 gaps=3 chunks=21
[decidir]       score=85 → ruta=match (MIN=60, MAX=90)
[generar_carta] 143 palabras, idioma=es
```

Dashboard en `http://localhost:8080`:

```
┌────────────────────────────────────────────────────┐
│ CRESTEGY                              match ✓      │
│ senior · AI Forward Engineer                       │
│                                                    │
│  85  ████████████████████░░  MIN 60    MAX 90     │
│                                                    │
│ matches          gaps            matches parciales │
│ Python ●         AWS Lambda ●    Docker → EC2 ●   │
│ RAG ●            DynamoDB ●      REST APIs ●       │
│ LangGraph ●      GraphQL ●                         │
│ spaCy ●                                            │
└────────────────────────────────────────────────────┘
```

---

## Cómo funciona

```
oferta (texto o URL)
  │
  ├─ parse_oferta      → extrae rol, empresa, stack, nivel, idioma
  │
  ├─ evaluar_match     → retrieval multi-query en ChromaDB (CV + GitHub + HF)
  │                      chain-of-thought 4 pasos · anti-alucinación
  │                      score 0–100 · matches / parciales / gaps / excesos
  │
  ├─ decidir           → 4 rutas según score y rubro (sin LLM)
  │
  ├─ buscar_empresa    → DuckDuckGo + Tavily fallback
  │
  └─ según ruta:
       match           → carta de motivación + info empresa
       gaps            → análisis de brechas con tiempo estimado
       over_qual       → por qué no conviene postularse
       fuera_de_rubro  → contraste de sectores
```

---

## Zonas de score

| Score | Ruta | Output |
|---|---|---|
| 0–59 | `gaps` | Qué estudiar para postularse |
| 60–90 | `match` | Carta de motivación + info empresa |
| 91–100 | `over_qualification` | Por qué no conviene postularse |
| cualquiera | `fuera_de_rubro` | Si la empresa no aplica al perfil |

---

## Setup

### Requisitos

- Docker + Docker Compose
- NVIDIA GPU (opcional — para Ollama en desarrollo local)
- 8GB RAM mínimo
- HuggingFace account con token (para inferencia en producción)

### Instalación

```bash
# 1. Clonar el repo
git clone https://github.com/gaxoblanco/job_agent.git
cd job_agent

# 2. Configurar variables de entorno
cp .env.example .env
# Editar .env con tus tokens

# 3. Levantar servicios
cd docker
docker compose up -d --build

# 4. Ingestar el perfil (CV + GitHub + HuggingFace)
docker exec job-agent-api python scripts/ingest.py
```

### Variables de entorno

```env
# LLM — "ollama" (local, gratis) | "huggingface" (API, mejor calidad)
MODEL_PROVIDER=ollama
OLLAMA_MODEL=llama3.1:8b

# HuggingFace (requerido para MODEL_PROVIDER=huggingface)
HF_API_TOKEN=hf_...
HF_MODEL=meta-llama/Llama-3.1-8B-Instruct

# Conectores (opcionales — mejoran la cobertura del perfil)
GITHUB_TOKEN=github_...
GITHUB_USERNAME=tu_usuario
HF_TOKEN=hf_...
HF_USERNAME=tu_usuario

# Web search (opcional — para buscar info de la empresa)
TAVILY_API_KEY=tvly_...

# Umbrales de matching
MIN_SCORE=60
MAX_SCORE=90
```

---

## Uso

### Dashboard web

```
http://localhost:8080
```

Pegá el texto de la oferta → analizá → resultado con score, matches, gaps y carta.

### CLI

```bash
# Analizar oferta desde archivo
winpty docker exec -it job-agent-api python scripts/chat.py --file //app/data/oferta.md

# Modo interactivo
winpty docker exec -it job-agent-api python scripts/chat.py
```

### API

```bash
curl -X POST http://localhost:8080/analyze \
  -H "Content-Type: application/json" \
  -d '{"oferta_texto": "texto completo de la oferta..."}'
```

---

## Fuentes del perfil

El agente construye el perfil del candidato combinando tres fuentes:

| Fuente | Chunks | Descripción |
|---|---|---|
| CV (PDF/Markdown) | ~40 | Experiencia, proyectos, skills |
| GitHub (repos pinneados) | ~6 | READMEs y descripciones |
| HuggingFace (spaces/modelos) | ~4 | Proyectos publicados |
| Resumen de experiencia | 1 | Años calculados dinámicamente |
| **Total** | **~51** | — |

Para actualizar el perfil después de cambios:

```bash
docker exec job-agent-api python scripts/ingest.py --reset
```

---

## Estructura del proyecto

```
job_agent/
├── app/
│   ├── agent.py              # Grafo LangGraph
│   ├── config.py             # Configuración centralizada
│   ├── main.py               # FastAPI — endpoints + dashboard
│   ├── state.py              # AgentState tipado
│   ├── utils.py              # Helpers de parseo y formato
│   ├── nodes/
│   │   ├── parse_oferta.py
│   │   ├── evaluar_match.py  # Chain-of-thought 4 pasos
│   │   ├── decidir.py        # Sin LLM — lógica pura
│   │   ├── buscar_empresa.py
│   │   ├── generar_carta.py
│   │   ├── explicar_gaps.py
│   │   ├── explicar_over_qual.py
│   │   └── explicar_fuera_de_rubro.py
│   └── templates/
│       └── dashboard.html
├── connectors/
│   ├── rag_cv.py             # ChromaDB retrieval (MMR)
│   ├── github_connector.py   # GitHub GraphQL — repos pinneados
│   ├── huggingface_connector.py
│   └── web_search.py         # DuckDuckGo + Tavily fallback
├── scripts/
│   ├── ingest.py             # Ingesta incremental (MD5)
│   ├── check_chroma.py       # Verificar chunks en ChromaDB
│   └── chat.py               # CLI interactivo
├── tests/
│   ├── test_nodes.py         # 56 tests unitarios (mocks)
│   ├── test_agent_eval.py    # Tests de integración + LLM-as-a-judge
│   └── knowledge/
│       └── tech_transfers.json  # Base de transferibilidad de skills
├── data/
│   └── cv/                   # CV en PDF o Markdown
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
└── docs/
    ├── ARQUITECTURA.md
    ├── DECISION_EVALUACION.md
    ├── LIMITACIONES_AGENTE.md
    └── JOB_MATCH_PROMPT.md   # Prompt portátil para Claude/ChatGPT
```

---

## Stack tecnológico

| Componente | Tecnología |
|---|---|
| Agente | LangGraph 0.3 · LangChain 0.3 |
| API | FastAPI 0.115 · Python 3.11 |
| Retrieval | ChromaDB 0.6.3 · nomic-embed-text · MMR k=10 |
| LLM inferencia | meta-llama/Llama-3.1-8B-Instruct via HuggingFace Inference API |
| LLM desarrollo | llama3.1:8b via Ollama (requiere GPU) |
| Infraestructura | Docker · Docker Compose · NVIDIA GPU |
| Testing | pytest 8.3 · LLM-as-a-judge (Ollama SDK) |

---

## Tests

```bash
# Suite completa (~15 min con GPU)
docker exec job-agent-api pytest tests/test_nodes.py tests/test_agent_eval.py -v

# Solo tests unitarios (~1 min)
docker exec job-agent-api pytest tests/test_nodes.py -v

# Solo tests con LLM-as-a-judge
docker exec job-agent-api pytest tests/test_agent_eval.py -v -s -k "geval"
```

| Suite | Tests | Tipo |
|---|---|---|
| `test_nodes.py` | 56 | Unitarios con mocks |
| `test_agent_eval.py` | 13 | Integración + GEval |

---

## Limitaciones

El agente corre con llama3.1:8b — un modelo de 8B parámetros. Esto implica:

- Puede ignorar instrucciones de estilo en la carta ("Me emociona", etc.)
- El análisis contextual de roles ambiguos es menos preciso que modelos más grandes
- Variabilidad de ±5-10 puntos en el score entre corridas

Para análisis de alta precisión (roles en inglés, consultoría, roles no convencionales), usar el **prompt portátil** en `docs/JOB_MATCH_PROMPT.md` con Claude o GPT-4o.

Ver análisis detallado en [`docs/LIMITACIONES_AGENTE.md`](docs/LIMITACIONES_AGENTE.md).

---

## ¿Sin Docker?

[`docs/JOB_MATCH_PROMPT.md`](docs/JOB_MATCH_PROMPT.md) contiene un prompt completo para usar en Claude.ai, ChatGPT o cualquier LLM web — sin setup, sin Docker, sin infraestructura.

**Cómo usarlo:**
1. Abrir el `.md` y copiar el bloque `PROMPT DEL SISTEMA`
2. Pegarlo en Claude.ai o ChatGPT junto con esta línea al inicio:
   `IMPORTANTE: NO construyas widgets ni hagas fetch. Devolvé ÚNICAMENTE el HTML completo empezando con <!DOCTYPE html>.`
3. Reemplazar `[PEGAR CV COMPLETO ACÁ]` con el CV en texto plano
4. Reemplazar `[PEGAR OFERTA COMPLETA ACÁ]` con el texto de la oferta
5. El LLM genera un **HTML completo** con el reporte — guardarlo como `.html` y abrirlo en el browser

**Qué incluye el prompt:**
- Los mismos 4 pasos del agente: leer CV → leer oferta → cruzar → validar anti-alucinación
- Reglas de scoring por nivel (proyectos en producción ≠ proyectos de práctica)
- Criterios de `fuera_de_rubro`, `over_qualification` y `gaps`
- Instrucciones de HTML con el mismo diseño visual del dashboard
- Lista de proyectos reales con nombres exactos para que la carta los cite bien

**Cuándo usar el prompt vs el agente:**

| Situación | Recomendado |
|---|---|
| Screening rápido de muchas ofertas | job_agent |
| Oferta en inglés o rol ambiguo | Prompt portátil |
| Sin internet / privacidad total | job_agent |
| Análisis de máxima precisión | Prompt portátil |
| Automatización / scripts | job_agent |

> Con Claude Sonnet o GPT-4o el prompt portátil supera la calidad del agente local —
> el CV completo en contexto reemplaza el RAG, y el modelo grande sigue las instrucciones
> con mayor fidelidad que llama3.1:8b. Ver [`docs/LIMITACIONES_AGENTE.md`](docs/LIMITACIONES_AGENTE.md).

---
