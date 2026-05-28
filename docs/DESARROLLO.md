# Job Match Agent — Plan de Desarrollo
## Gastón Blanco · job_agent

> **Documento de seguimiento.** Actualizar el estado de cada paso a medida que se completa.
> Cada fase tiene un checkpoint verificable — el proyecto se puede retomar desde cualquier punto.
> Última actualización: Mayo 2026 — plan inicial, pre-código.

---

## Cómo usar este documento

Cada paso tiene:
- **Qué se construye** — archivos que se crean o modifican
- **Cómo verificar** — comando o prueba concreta que confirma que el paso está completo
- **Estado** — `⬜ pendiente` / `🔄 en progreso` / `✅ completo` / `⚠️ bloqueado`

Al retomar el proyecto, leer este documento de arriba hacia abajo hasta encontrar
el primer paso que no esté `✅ completo`. Empezar desde ahí.

**Documentos de referencia por fase:**

| Fase | Documento principal |
|---|---|
| 1 — Estructura base | `INFRAESTRUCTURA.md` |
| 2 — Contratos de datos | `AGENTE.md` |
| 3 — Ingesta | `FUENTES.md` |
| 4 — Nodos | `MODELO.md` + `AGENTE.md` |
| 5 — Grafo | `AGENTE.md` |
| 6 — API | `ARQUITECTURA.md` |
| 7 — Tests | `AGENTE.md` (sección 7) |
| 8 — Integración final | `INFRAESTRUCTURA.md` (sección 6) |

---

## Índice de fases

- [Fase 1 — Estructura base y Docker](#fase-1-estructura-base-y-docker)
- [Fase 2 — Contratos de datos](#fase-2-contratos-de-datos)
- [Fase 3 — Ingesta de fuentes](#fase-3-ingesta-de-fuentes)
- [Fase 4 — Nodos del agente](#fase-4-nodos-del-agente)
- [Fase 5 — Grafo LangGraph](#fase-5-grafo-langgraph)
- [Fase 6 — API FastAPI](#fase-6-api-fastapi)
- [Fase 7 — Tests](#fase-7-tests)
- [Fase 8 — Integración y verificación final](#fase-8-integracion-y-verificacion-final)

---

## Fase 1 — Estructura base y Docker

> **Objetivo:** el proyecto corre en Docker, los tres contenedores levantan
> y se comunican correctamente. No hay lógica de agente todavía.

---

### 1.1 — Estructura de carpetas `⬜`

Crear la estructura de directorios del proyecto desde cero.

**Qué se crea:**

```
job_agent/
├── app/
│   └── nodes/
├── connectors/
├── data/
│   └── cv/
├── docker/
├── docs/
├── scripts/
└── tests/
```

```bash
mkdir -p app/nodes connectors data/cv docker docs scripts tests
```

**Cómo verificar:**

```bash
ls -la
# Debe mostrar todas las carpetas listadas arriba
```

---

### 1.2 — Archivos de configuración base `⬜`

Crear los archivos de configuración que no tienen lógica de negocio.

**Qué se crea:**

- `.env.example` — template de variables de entorno (ver `INFRAESTRUCTURA.md` sección 3)
- `.env` — variables reales (nunca se commitea)
- `.gitignore` — excluir `.env`, `data/cv/*.pdf`, `__pycache__`, etc.
- `requirements.txt` — dependencias Python (ver `INFRAESTRUCTURA.md` sección 5)
- `README.md` — descripción mínima del proyecto

**Contenido de `.gitignore`:**

```gitignore
# Entorno
.env
__pycache__/
*.pyc
.pytest_cache/

# Datos del usuario — no commitear CVs personales
data/cv/*.pdf
data/cv/*.md
data/cv/.ingest_state.json

# Docker
docker/docker-compose.override.yml

# IDEs
.vscode/
.idea/
```

**Cómo verificar:**

```bash
cat .env.example   # debe mostrar todas las variables documentadas
cat requirements.txt  # debe tener todas las dependencias
```

---

### 1.3 — Docker: Dockerfile y docker-compose.yml `⬜`

Crear la configuración Docker. En este punto la imagen de la API puede no
tener código de aplicación — solo la estructura.

**Qué se crea:**

- `docker/Dockerfile` — imagen de la API (ver `INFRAESTRUCTURA.md` sección 5)
- `docker/docker-compose.yml` — tres servicios (ver `INFRAESTRUCTURA.md` sección 4)

**Qué se crea en `app/` para que el build no falle:**

```python
# app/main.py — versión mínima, solo para verificar que el contenedor arranca

from fastapi import FastAPI

app = FastAPI(title="job-agent")

@app.get("/health")
async def health():
    return {"status": "ok"}
```

**Cómo verificar:**

```bash
# Build de la imagen
docker compose -f docker/docker-compose.yml build

# Levantar todos los contenedores
docker compose -f docker/docker-compose.yml up -d

# Verificar que los tres contenedores están corriendo
docker compose -f docker/docker-compose.yml ps
# Debe mostrar job-agent-api, job-agent-chroma, job-agent-ollama en estado "running"

# Verificar la API responde
curl http://localhost:8080/health
# {"status": "ok"}
```

**Checkpoint 1 ✅:** los tres contenedores corren y la API responde en `/health`.

---

### 1.4 — Ollama: descargar modelos `⬜`

Descargar los modelos necesarios en el contenedor Ollama.

**Comandos:**

```bash
# Modelo de embeddings — siempre necesario
docker exec job-agent-ollama ollama pull nomic-embed-text

# Modelo LLM — solo en desarrollo (MODEL_PROVIDER=ollama)
docker exec job-agent-ollama ollama pull llama3.1:8b
```

`llama3.1:8b` pesa ~4.7GB — puede tardar varios minutos.

**Cómo verificar:**

```bash
docker exec job-agent-ollama ollama list
# Debe mostrar nomic-embed-text y llama3.1:8b (en desarrollo)
```

---

## Fase 2 — Contratos de datos

> **Objetivo:** los módulos de configuración y contratos de datos están listos.
> Todos los nodos posteriores los importan — este es el cimiento.

---

### 2.1 — `app/state.py` — AgentState `⬜`

Definir el TypedDict que es el contrato entre nodos.
Ver `AGENTE.md` sección 2 para la definición completa con comentarios.

**Qué se crea:** `app/state.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.state import AgentState
print('AgentState OK — campos:', list(AgentState.__annotations__.keys()))
"
# Debe listar todos los campos: oferta_texto, oferta_url, oferta, chunks_cv, ...
```

---

### 2.2 — `app/config.py` — configuración centralizada `⬜`

Variables de entorno y función `get_llm()` que devuelve el proveedor correcto
según `MODEL_PROVIDER`. Ver `MODELO.md` sección 2.

**Qué se crea:** `app/config.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.config import get_llm, CHROMA_HOST, MIN_SCORE, MAX_SCORE
print('CHROMA_HOST:', CHROMA_HOST)
print('MIN_SCORE:', MIN_SCORE)
print('MAX_SCORE:', MAX_SCORE)
llm = get_llm()
print('LLM provider:', type(llm).__name__)
"
```

---

### 2.3 — `app/utils.py` — helpers compartidos `⬜`

Helper `parsear_json_llm()` que maneja los 4 casos de formato sucio del LLM.
Ver `MODELO.md` sección 5.

**Qué se crea:** `app/utils.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.utils import parsear_json_llm

# Caso 1: JSON limpio
r1 = parsear_json_llm('{\"score\": 75}')
assert r1['score'] == 75, 'Caso 1 falló'

# Caso 2: JSON con markdown
r2 = parsear_json_llm('\`\`\`json\n{\"score\": 75}\n\`\`\`')
assert r2['score'] == 75, 'Caso 2 falló'

# Caso 3: texto antes del JSON
r3 = parsear_json_llm('Aquí el resultado: {\"score\": 75}')
assert r3['score'] == 75, 'Caso 3 falló'

print('parsear_json_llm — todos los casos OK')
"
```

---

## Fase 3 — Ingesta de fuentes

> **Objetivo:** los CVs (y opcionalmente GitHub y HuggingFace) están vectorizados
> en ChromaDB y el retrieval devuelve chunks relevantes.
> Este es el prerequisito para que `evaluar_match` tenga datos.

---

### 3.1 — `connectors/rag_cv.py` — retrieval de ChromaDB `⬜`

Conector que inicializa el cliente ChromaDB y expone la función de retrieval MMR.
Ver `FUENTES.md` sección 2 (parámetros de retrieval).

**Qué se crea:** `connectors/rag_cv.py`

**Cómo verificar** (requiere que la colección ya tenga datos — hacer después del 3.4):

```bash
docker exec job-agent-api python -c "
from connectors.rag_cv import get_retriever
retriever = get_retriever()
print('Retriever inicializado:', type(retriever).__name__)
"
```

---

### 3.2 — `connectors/github_connector.py` — repos GitHub `⬜`

Fetch de repos starred del usuario. Fallback a pinneados si starred no disponible.
Retorna lista de dicts con `nombre`, `descripcion`, `readme`, `topics`, `lenguajes`, `estrellas`, `url`.
Se omite silenciosamente si `GITHUB_TOKEN` no está en `.env`.
Ver `FUENTES.md` sección 3.

**Qué se crea:** `connectors/github_connector.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from connectors.github_connector import fetch_repos
repos = fetch_repos()
print(f'Repos encontrados: {len(repos)}')
if repos:
    print('Primer repo:', repos[0]['nombre'])
"
# Si GITHUB_TOKEN no está configurado, debe imprimir "Repos encontrados: 0" sin error
```

---

### 3.3 — `connectors/huggingface_connector.py` — modelos y spaces HF `⬜`

Fetch de modelos y spaces públicos del usuario via API HuggingFace.
Se omite silenciosamente si `HF_USERNAME` no está en `.env`.
Ver `FUENTES.md` sección 4.

**Qué se crea:** `connectors/huggingface_connector.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from connectors.huggingface_connector import fetch_profile
items = fetch_profile()
print(f'Items encontrados: {len(items)}')
if items:
    print('Primer item:', items[0]['nombre'], '—', items[0]['subtipo'])
"
```

---

### 3.4 — `scripts/ingest.py` — ingesta incremental `⬜`

Script que coordina la ingesta de todas las fuentes persistidas:
1. Lee PDFs y Markdown de `data/cv/`
2. Fetch de GitHub (si configurado)
3. Fetch de HuggingFace (si configurado)
4. Chunkea y vectoriza todo en ChromaDB colección `job_agent_cv`
5. Detecta cambios por hash MD5 (CV) o `updated_at` (GitHub)

Ver `FUENTES.md` para detalles de chunking y metadata.

**Qué se crea:** `scripts/ingest.py`

**Cómo verificar:**

```bash
# Correr ingesta (requiere al menos un CV en data/cv/)
docker exec job-agent-api python scripts/ingest.py

# Verificar chunks en ChromaDB
docker exec job-agent-api python scripts/check_chroma.py
# Debe mostrar algo como:
# [cv]          cv_2024        → 18 chunks
# [github]      mi_repo        → 3 chunks
# [huggingface] mi_modelo      → 1 chunk
```

**Checkpoint 2 ✅:** `check_chroma.py` muestra chunks de al menos un CV.

---

### 3.5 — `scripts/check_chroma.py` — verificación de colección `⬜`

Script que lista todo lo que hay en ChromaDB: tipo, fuente y cantidad de chunks.
Útil para debug y para verificar ingestas.

**Qué se crea:** `scripts/check_chroma.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python scripts/check_chroma.py
# Output esperado (ejemplo):
# Colección: job_agent_cv
# ─────────────────────────────
# [cv]          cv_2024       → 18 chunks
# [cv]          cv_en_2024    → 15 chunks
# ─────────────────────────────
# Total: 33 chunks
```

---

## Fase 4 — Nodos del agente

> **Objetivo:** cada nodo está implementado y verificado de forma aislada.
> Ningún nodo depende de que el grafo exista — se pueden testear con dicts.

Orden de implementación: de menos a más dependencias.
`decidir` primero porque es el más simple (sin LLM).
`parse_oferta` segundo porque todos los demás lo necesitan.

---

### 4.1 — `app/nodes/decidir.py` `⬜`

Lógica de umbrales pura, sin LLM. Lee `evaluacion["score"]` y `evaluacion["fuera_de_rubro"]`
y devuelve `{"ruta": "match" | "gaps" | "over_qualification" | "fuera_de_rubro" | "error"}`.
`fuera_de_rubro` tiene prioridad sobre el score.
Ver `AGENTE.md` sección 4.

**Qué se crea:** `app/nodes/decidir.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.nodes.decidir import decidir

casos = [
    ({'evaluacion': {'score': 75, 'fuera_de_rubro': False}}, 'match'),
    ({'evaluacion': {'score': 45, 'fuera_de_rubro': False}}, 'gaps'),
    ({'evaluacion': {'score': 95, 'fuera_de_rubro': False}}, 'over_qualification'),
    ({'evaluacion': {'score': 75, 'fuera_de_rubro': True}},  'fuera_de_rubro'),
    ({},                                                       'error'),
]

for state, esperado in casos:
    resultado = decidir(state)
    ok = '✅' if resultado['ruta'] == esperado else '❌'
    print(f'{ok} score={state.get(\"evaluacion\", {}).get(\"score\", \"N/A\")} fuera_rubro={state.get(\"evaluacion\", {}).get(\"fuera_de_rubro\", \"N/A\")} → {resultado[\"ruta\"]} (esperado: {esperado})')
"
```

---

### 4.2 — `app/nodes/parse_oferta.py` `⬜`

Extrae la estructura de la oferta via LLM. Si hay URL, hace fetch primero.
Detecta idioma y sector. Ver `MODELO.md` sección 4 para el prompt completo.

**Qué se crea:** `app/nodes/parse_oferta.py`

**Cómo verificar** (requiere LLM disponible):

```bash
docker exec job-agent-api python -c "
from app.nodes.parse_oferta import parse_oferta

state = {
    'oferta_texto': '''
    Senior Python Developer - TechCorp
    We are looking for a Senior Python Developer with 5+ years of experience.
    Required: Python, FastAPI, Docker, PostgreSQL.
    Nice to have: Kubernetes, Redis.
    Remote work. Competitive salary + equity.
    ''',
    'oferta_url': None
}

resultado = parse_oferta(state)
oferta = resultado['oferta']
print('rol:', oferta['rol'])
print('empresa:', oferta['empresa'])
print('idioma:', oferta['idioma'])
print('nivel:', oferta['nivel'])
print('stack_requerido:', oferta['stack_requerido'])
print('beneficios:', oferta['beneficios'])
"
```

---

### 4.3 — `app/nodes/evaluar_match.py` `⬜`

Recupera chunks de ChromaDB y evalúa el match via LLM.
Detecta `fuera_de_rubro`. Devuelve score + justificación + gaps + excesos.
Ver `MODELO.md` sección 4 para el prompt completo.

**Qué se crea:** `app/nodes/evaluar_match.py`

**Requiere:** ChromaDB con datos (Fase 3 completa).

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.nodes.evaluar_match import evaluar_match

# Usar la oferta parseada del paso anterior
state = {
    'oferta': {
        'rol': 'Senior Python Developer',
        'empresa': 'TechCorp',
        'sector': 'tech',
        'nivel': 'senior',
        'idioma': 'en',
        'stack_requerido': ['Python', 'FastAPI', 'Docker'],
        'stack_deseable': ['Kubernetes'],
        'requisitos': ['5+ years Python', 'REST APIs', 'Docker'],
        'nice_to_have': [],
        'beneficios': ['equity', 'remote'],
        'modalidad': 'remoto',
        'descripcion': 'Senior Python Developer for backend systems'
    }
}

resultado = evaluar_match(state)
ev = resultado['evaluacion']
print('score:', ev['score'])
print('fuera_de_rubro:', ev['fuera_de_rubro'])
print('matches:', ev['matches'][:2])
print('gaps:', ev['gaps'][:2])
print('chunks recuperados:', len(resultado['chunks_cv']))
"
```

---

### 4.4 — `connectors/web_search.py` `⬜`

DuckDuckGo con fallback a Tavily. Retorna lista de resultados estructurados.
Ver `FUENTES.md` sección 6.

**Qué se crea:** `connectors/web_search.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from connectors.web_search import buscar

resultados = buscar('Mercado Libre empresa tecnología cultura')
print(f'Resultados: {len(resultados)}')
for r in resultados[:2]:
    print(' -', r['titulo'][:60])
"
```

---

### 4.5 — `app/nodes/buscar_empresa.py` `⬜`

Web search de la empresa + síntesis via LLM. Solo se llama en ruta `"match"`.
Ver `MODELO.md` sección 4 para el prompt.

**Qué se crea:** `app/nodes/buscar_empresa.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.nodes.buscar_empresa import buscar_empresa

state = {
    'oferta': {
        'empresa': 'Mercado Libre',
        'rol': 'Senior Python Developer',
        'idioma': 'es'
    }
}

resultado = buscar_empresa(state)
info = resultado['empresa_info']
print('descripcion:', info['descripcion'][:100])
print('pros:', info['pros'][:2])
print('contras:', info['contras'][:2])
print('fuentes:', len(info['fuentes']))
"
```

---

### 4.6 — `app/nodes/generar_carta.py` `⬜`

Genera la carta de motivación en el idioma de la oferta. `temperature=0.5`.
Ver `MODELO.md` sección 4 para el prompt.

**Qué se crea:** `app/nodes/generar_carta.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.nodes.generar_carta import generar_carta

state = {
    'oferta': {
        'rol': 'Senior Python Developer',
        'empresa': 'Mercado Libre',
        'nivel': 'senior',
        'stack_requerido': ['Python', 'FastAPI'],
        'descripcion': 'Backend developer for payments platform',
        'beneficios': ['remote', 'equity'],
        'idioma': 'es'
    },
    'evaluacion': {
        'score': 78,
        'matches': ['Python 5 años', 'FastAPI', 'Docker'],
        'gaps': []
    },
    'empresa_info': {
        'descripcion': 'Mercado Libre es la plataforma de e-commerce líder en LatAm.',
        'cultura': 'Cultura de innovación y ownership.',
        'tecnologia': 'Python, Go, Kubernetes',
        'pros': ['empresa líder', 'tech stack moderno'],
        'contras': [],
        'fuentes': []
    },
    'chunks_cv': []
}

resultado = generar_carta(state)
carta = resultado['carta']
print(carta[:300])
print('...')
print(f'[Longitud total: {len(carta)} caracteres]')
"
```

---

### 4.7 — `app/nodes/explicar_gaps.py` `⬜`

Análisis de brechas con sugerencias concretas para cerrarlas.
Ver `MODELO.md` sección 4 para el prompt.

**Qué se crea:** `app/nodes/explicar_gaps.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.nodes.explicar_gaps import explicar_gaps

state = {
    'oferta': {
        'rol': 'Senior Python Developer',
        'empresa': 'TechCorp',
        'nivel': 'senior',
        'stack_requerido': ['Python', 'Kubernetes', 'Go'],
        'requisitos': ['5+ años Python', 'Kubernetes prod', 'Go básico'],
        'idioma': 'es'
    },
    'evaluacion': {
        'score': 45,
        'matches': ['Python'],
        'gaps': ['Kubernetes', 'Go'],
        'excesos': []
    }
}

resultado = explicar_gaps(state)
analisis = resultado['gaps_analisis']
print('resumen:', analisis['resumen'])
print('gaps_criticos:', analisis['gaps_criticos'])
print('como_cerrarlos:', analisis['como_cerrarlos'][:1])
"
```

---

### 4.8 — `app/nodes/explicar_over_qual.py` `⬜`

Análisis de sobre-calificación con evaluación de si vale la pena postularse igual.
Ver `MODELO.md` sección 4 para el prompt.

**Qué se crea:** `app/nodes/explicar_over_qual.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.nodes.explicar_over_qual import explicar_over_qual

state = {
    'oferta': {
        'rol': 'Junior Python Developer',
        'empresa': 'StartupXYZ',
        'nivel': 'junior',
        'stack_requerido': ['Python', 'Django'],
        'beneficios': ['buen ambiente', 'flexible'],
        'idioma': 'es'
    },
    'evaluacion': {
        'score': 94,
        'matches': ['Python', 'Django', 'FastAPI', 'Docker', 'AWS'],
        'gaps': [],
        'excesos': ['seniority', 'DevOps', 'arquitectura']
    }
}

resultado = explicar_over_qual(state)
analisis = resultado['over_analisis']
print('resumen:', analisis['resumen'])
print('riesgos:', analisis['riesgos'])
print('excepciones:', analisis['excepciones'])
"
```

---

### 4.9 — `app/nodes/explicar_fuera_de_rubro.py` `⬜`

Explica el desajuste de sector. Evalúa si podría aplicar de todas formas.
Ver `MODELO.md` sección 4 para el prompt.

**Qué se crea:** `app/nodes/explicar_fuera_de_rubro.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.nodes.explicar_fuera_de_rubro import explicar_fuera_de_rubro

state = {
    'oferta': {
        'rol': 'Analista Comercial',
        'empresa': 'Importadora SA',
        'sector': 'importación/exportación',
        'idioma': 'es'
    },
    'evaluacion': {
        'score': 20,
        'fuera_de_rubro': True,
        'razon_fuera_de_rubro': 'La empresa opera en logística de commodities, sin aplicación de ML/Python'
    },
    'chunks_cv': []
}

resultado = explicar_fuera_de_rubro(state)
analisis = resultado['rubro_analisis']
print('resumen:', analisis['resumen'])
print('sector_oferta:', analisis['sector_oferta'])
print('sector_perfil:', analisis['sector_perfil'])
print('podria_aplicar:', analisis['podria_aplicar'])
"
```

**Checkpoint 3 ✅:** todos los nodos responden correctamente con inputs fabricados.

---

## Fase 5 — Grafo LangGraph

> **Objetivo:** el grafo conecta todos los nodos y las cuatro rutas funcionan
> de punta a punta con un request real.

---

### 5.1 — `app/agent.py` — grafo completo `⬜`

Ensamblar el grafo LangGraph con todos los nodos y aristas condicionales.
Ver `AGENTE.md` sección 3 para el código completo del grafo.

**Qué se crea:** `app/agent.py`

**Cómo verificar:**

```bash
docker exec job-agent-api python -c "
from app.agent import build_graph
graph = build_graph()
print('Grafo compilado OK')
print('Nodos:', list(graph.nodes.keys()))
"
```

---

### 5.2 — Test de ruta completa: `"match"` `⬜`

Correr el grafo completo con una oferta real pegada como texto.
Verificar que el output tiene `carta`, `empresa_info` y `evaluacion`.

**Cómo verificar:**

```bash
docker exec -it job-agent-api python -c "
import json
from app.agent import build_graph

graph = build_graph()

resultado = graph.invoke({
    'oferta_texto': '''
    Senior Python Developer - Mercado Libre
    Buscamos un desarrollador Python senior para nuestro equipo de pagos.
    Requerido: Python 5+ años, FastAPI, Docker, PostgreSQL.
    Nice to have: Kubernetes, Redis.
    100% remoto. Sueldo competitivo + equity + cobertura médica.
    ''',
    'oferta_url': None
})

print('=== RESULTADO ===')
print('ruta:', resultado['ruta'])
print('score:', resultado['evaluacion']['score'])
print('fuera_de_rubro:', resultado['evaluacion']['fuera_de_rubro'])
print('carta (primeros 200 chars):', resultado.get('carta', '')[:200])
print('error:', resultado.get('error'))
"
```

---

### 5.3 — Test de ruta completa: `"gaps"` `⬜`

Usar una oferta que pida tecnologías que claramente no están en el CV.

**Cómo verificar:**

```bash
docker exec -it job-agent-api python -c "
from app.agent import build_graph
graph = build_graph()

resultado = graph.invoke({
    'oferta_texto': '''
    Rust Systems Engineer - DeepTech
    We need a Rust engineer with 5+ years building low-level systems.
    Required: Rust, C++, WASM, embedded systems, real-time OS.
    ''',
    'oferta_url': None
})

print('ruta:', resultado['ruta'])
print('score:', resultado['evaluacion']['score'])
if resultado.get('gaps_analisis'):
    print('gaps_criticos:', resultado['gaps_analisis']['gaps_criticos'])
print('error:', resultado.get('error'))
"
```

---

### 5.4 — Test de ruta completa: `"over_qualification"` `⬜`

Usar una oferta junior con tecnologías que están bien cubiertas en el CV.

---

### 5.5 — Test de ruta completa: `"fuera_de_rubro"` `⬜`

Usar una oferta de una empresa que no tenga nada que ver con el sector del perfil.

**Checkpoint 4 ✅:** las cuatro rutas producen outputs correctos con ofertas reales.

---

## Fase 6 — API FastAPI

> **Objetivo:** el agente es accesible via HTTP. El endpoint `/analyze` recibe
> una oferta y devuelve el resultado estructurado.

---

### 6.1 — `app/main.py` — endpoint `/analyze` completo `⬜`

Reemplazar el `main.py` mínimo de la Fase 1 con la versión completa.
Incluir `/analyze`, `/health` con checks reales y warmup de embeddings.
Ver `INFRAESTRUCTURA.md` sección 10 para el healthcheck.

**Qué se modifica:** `app/main.py`

**Cómo verificar:**

```bash
# Health con checks reales
curl http://localhost:8080/health
# {"status": "ok", "checks": {"chroma": "ok", "ollama": "ok"}}

# Análisis via API
curl -X POST http://localhost:8080/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "oferta_texto": "Senior Python Developer. Required: Python, FastAPI, Docker.",
    "oferta_url": null
  }'
# Debe devolver JSON con score, ruta, carta o analisis según corresponda
```

---

### 6.2 — `scripts/chat.py` — CLI interactiva `⬜`

CLI para testear el agente pegando una oferta directamente en la terminal.
Muestra el resultado de forma legible (no JSON crudo).

**Qué se crea:** `scripts/chat.py`

**Cómo verificar:**

```bash
docker exec -it job-agent-api python scripts/chat.py
# Debe mostrar un prompt donde pegar la oferta
# Al pegar texto y presionar Enter, muestra el análisis completo formateado
```

**Checkpoint 5 ✅:** el endpoint `/analyze` responde con JSON válido y la CLI muestra el resultado legible.

---

## Fase 7 — Tests

> **Objetivo:** los tests unitarios de los nodos críticos están escritos y pasan.
> No se testea el LLM real — se mockean las llamadas.

---

### 7.1 — `tests/test_nodes.py` — tests unitarios de nodos `⬜`

Tests sin LLM real para los nodos determinísticos y para los casos de error.
El nodo `decidir` tiene cobertura completa — es el más crítico.

**Qué se crea:** `tests/test_nodes.py`

**Casos mínimos a cubrir:**

```
decidir:
  ✅ score en rango → "match"
  ✅ score bajo → "gaps"
  ✅ score alto → "over_qualification"
  ✅ fuera_de_rubro=True con score válido → "fuera_de_rubro" (prioridad)
  ✅ evaluacion ausente → "error"
  ✅ evaluacion sin campo score → "error"

parse_oferta (con LLM mockeado):
  ✅ oferta en español → idioma="es"
  ✅ oferta en inglés → idioma="en"
  ✅ fetch de URL falla → usa oferta_texto como fallback

evaluar_match (con LLM mockeado):
  ✅ fuera_de_rubro=True en respuesta del LLM → se propaga al estado
  ✅ LLM no devuelve score numérico → ruta="error"
```

**Cómo verificar:**

```bash
docker exec job-agent-api pytest tests/test_nodes.py -v
# Todos los tests deben pasar
```

---

### 7.2 — `tests/test_ingest.py` — tests de ingesta `⬜`

Tests de la lógica de ingesta: detección de cambios, chunking, metadata.

**Casos mínimos:**

```
✅ PDF nuevo se vectoriza con metadata correcta
✅ Markdown nuevo se vectoriza con pagina=None
✅ PDF sin cambios (mismo hash) se skipea
✅ PDF modificado (distinto hash) re-vectoriza
✅ GitHub omitido si GITHUB_TOKEN no está configurado
✅ HuggingFace omitido si HF_USERNAME no está configurado
```

**Cómo verificar:**

```bash
docker exec job-agent-api pytest tests/test_ingest.py -v
```

---

### 7.3 — `tests/test_agent.py` — tests de integración del grafo `⬜`

Tests del grafo completo con todos los componentes externos mockeados
(LLM, ChromaDB, web search).

**Casos mínimos:**

```
✅ ruta "match" → carta presente, gaps_analisis ausente
✅ ruta "gaps" → gaps_analisis presente, carta ausente
✅ ruta "over_qualification" → over_analisis presente
✅ ruta "fuera_de_rubro" → rubro_analisis presente
✅ error en parse_oferta → estado tiene campo "error"
✅ fallo de web search → carta se genera igual (empresa_info con campos vacíos)
```

**Cómo verificar:**

```bash
docker exec job-agent-api pytest tests/test_agent.py -v

# Todos los tests juntos
docker exec job-agent-api pytest tests/ -v
```

**Checkpoint 6 ✅:** todos los tests pasan.

---

## Fase 8 — Integración y verificación final

> **Objetivo:** el sistema completo funciona de punta a punta en ambos entornos.
> Listo para uso real.

---

### 8.1 — Verificación de punta a punta en desarrollo `⬜`

Correr el agente con tres ofertas reales: una que resulte match, una con gaps,
y una fuera de rubro. Verificar que el output es coherente en los tres casos.

**Cómo verificar:**

```bash
# Usar la CLI para testear con ofertas reales
docker exec -it job-agent-api python scripts/chat.py
```

Criterios de aceptación:
- El score es coherente con el CV real
- La carta menciona información específica de la empresa buscada
- Los gaps identificados son reales y las sugerencias son concretas
- El idioma del output coincide con el idioma de la oferta

---

### 8.2 — Cambiar a `MODEL_PROVIDER=huggingface` y re-verificar `⬜`

Cambiar `.env` a `MODEL_PROVIDER=huggingface`, reiniciar la API y repetir
una oferta de cada ruta.

```bash
# Cambiar MODEL_PROVIDER en .env
# Reiniciar solo la API
docker compose -f docker/docker-compose.yml restart api

# Esperar que arranque
sleep 10

# Verificar health
curl http://localhost:8080/health

# Testear con la CLI
docker exec -it job-agent-api python scripts/chat.py
```

Verificar que los outputs son equivalentes a los de Ollama.

---

### 8.3 — Deploy en Raspberry Pi `⬜`

Copiar el proyecto a la Raspberry Pi y arrancar en producción.

```bash
# En la Raspberry Pi
git clone <repo> job_agent
cd job_agent

# Configurar .env para producción
cp .env.example .env
# Editar: MODEL_PROVIDER=huggingface, HF_API_TOKEN=..., etc.

# Copiar CVs
# (via scp desde la máquina de desarrollo)
scp data/cv/*.pdf pi@raspberrypi:~/job_agent/data/cv/

# Levantar (sin override de GPU — se ignora silenciosamente)
docker compose -f docker/docker-compose.yml up -d

# Descargar solo el modelo de embeddings (no el LLM)
docker exec job-agent-ollama ollama pull nomic-embed-text

# Ingestar
docker exec job-agent-api python scripts/ingest.py

# Verificar
curl http://localhost:8080/health
docker exec -it job-agent-api python scripts/chat.py
```

---

### 8.4 — Documentación final `⬜`

Actualizar los documentos con lo que cambió durante el desarrollo:
- Prompts que se ajustaron
- Parámetros que se modificaron
- Decisiones nuevas que surgieron

Actualizar las fechas en el encabezado de cada documento.

**Checkpoint final ✅:** el agente corre en Raspberry Pi, procesa ofertas reales
y produce outputs coherentes en español e inglés.

---

## Resumen de checkpoints

| Checkpoint | Qué verifica | Fase |
|---|---|---|
| ✅ 1 | Tres contenedores corren, `/health` responde | 1.3 |
| ✅ 2 | `check_chroma.py` muestra chunks de al menos un CV | 3.4 |
| ✅ 3 | Todos los nodos responden con inputs fabricados | 4.9 |
| ✅ 4 | Las cuatro rutas del grafo producen outputs correctos | 5.5 |
| ✅ 5 | `/analyze` responde con JSON válido, CLI funciona | 6.2 |
| ✅ 6 | Todos los tests pasan | 7.3 |
| ✅ Final | El agente corre en Raspberry Pi con ofertas reales | 8.3 |
