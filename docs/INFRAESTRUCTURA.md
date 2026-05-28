# Job Match Agent — Infraestructura
## Gastón Blanco · job_agent

> **Documento vivo.** Se actualiza cuando cambia la configuración de contenedores o el deploy.
> Última actualización: Mayo 2026 — documento inicial, pre-código.

---

## Índice

1. [Visión general](#1-vision-general)
2. [Contenedores](#2-contenedores)
3. [Variables de entorno](#3-variables-de-entorno)
4. [docker-compose.yml](#4-docker-composeyml)
5. [Dockerfile](#5-dockerfile)
6. [Comandos de operación](#6-comandos-de-operacion)
7. [Dos entornos](#7-dos-entornos)
8. [Raspberry Pi — consideraciones de producción](#8-raspberry-pi-consideraciones-de-produccion)
9. [Volúmenes y persistencia](#9-volumenes-y-persistencia)
10. [Healthchecks](#10-healthchecks)
11. [Decisiones de diseño](#11-decisiones-de-diseno)

---

## 1. Visión general

Todo corre en Docker. La máquina host (desarrollo o Raspberry Pi) no tiene
dependencias directas — solo Docker y Docker Compose.

Tres contenedores en todos los entornos:

```
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  job-agent-api   │     │  job-agent-chroma │     │  job-agent-ollama│
│                  │     │                  │     │                  │
│  FastAPI         │────▶│  ChromaDB        │◀────│  nomic-embed-    │
│  LangGraph agent │     │  colección:      │     │  text embeddings │
│  puerto 8080     │     │  job_agent_cv    │     │  puerto 11434    │
│                  │     │  puerto 8000     │     │                  │
└──────────────────┘     └──────────────────┘     └──────────────────┘
```

El contenedor `api` es el único que cambia de comportamiento entre entornos:
- **Desarrollo:** llama a Ollama para LLM (GPU disponible)
- **Producción:** llama a HuggingFace Inference API para LLM (sin GPU)

`chroma` y `ollama` son idénticos en ambos entornos.

---

## 2. Contenedores

### `job-agent-api`

| Campo | Valor |
|---|---|
| Imagen base | `python:3.11-slim` |
| Puerto expuesto | `8080` |
| Punto de entrada | `uvicorn app.main:app --host 0.0.0.0 --port 8080` |
| Depende de | `job-agent-chroma`, `job-agent-ollama` |
| Volúmenes montados | `./data:/app/data` |

Contiene toda la lógica del agente: FastAPI, LangGraph, nodos, conectores, scripts.

---

### `job-agent-chroma`

| Campo | Valor |
|---|---|
| Imagen | `chromadb/chroma:latest` |
| Puerto expuesto | `8000` (interno) — no expuesto al host |
| Persistencia | volumen `chroma_data` |
| Configuración | `CHROMA_SERVER_AUTH_CREDENTIALS_PROVIDER=none` (sin auth, red interna) |

ChromaDB corre en modo servidor HTTP.
La API se conecta via `http://job-agent-chroma:8000`.
No se expone al host — solo accesible dentro de la red Docker.

---

### `job-agent-ollama`

| Campo | Valor |
|---|---|
| Imagen | `ollama/ollama:latest` |
| Puerto expuesto | `11434` (interno) — no expuesto al host |
| Persistencia | volumen `ollama_models` |
| Modelo cargado | `nomic-embed-text` (embeddings) |
| Modelo adicional (desarrollo) | `llama3.1:8b` (LLM local) |

En producción (Raspberry Pi), Ollama solo sirve `nomic-embed-text`.
El LLM va via HuggingFace API — Ollama no carga `llama3.1:8b` en producción.

---

## 3. Variables de entorno

Todas las variables van en `.env` en la raíz del proyecto.
`.env` nunca se commitea — `.env.example` es el template en el repo.

### `.env.example`

```env
# ── ENTORNO ────────────────────────────────────────────────────────────────
# "development" o "production"
ENVIRONMENT=development

# ── LLM ────────────────────────────────────────────────────────────────────
# "ollama" para desarrollo con GPU, "huggingface" para producción
MODEL_PROVIDER=ollama

# Ollama — solo si MODEL_PROVIDER=ollama
OLLAMA_BASE_URL=http://job-agent-ollama:11434
OLLAMA_MODEL=llama3.1:8b

# HuggingFace — solo si MODEL_PROVIDER=huggingface
HF_API_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
HF_MODEL=meta-llama/Llama-3.1-8B-Instruct

# ── EMBEDDINGS ─────────────────────────────────────────────────────────────
# Siempre via Ollama — mismo en desarrollo y producción
EMBED_MODEL=nomic-embed-text
EMBED_BASE_URL=http://job-agent-ollama:11434

# ── CHROMADB ───────────────────────────────────────────────────────────────
CHROMA_HOST=job-agent-chroma
CHROMA_PORT=8000
CHROMA_COLLECTION=job_agent_cv

# ── UMBRALES DE MATCHING ───────────────────────────────────────────────────
MIN_SCORE=60
MAX_SCORE=90

# ── GITHUB ─────────────────────────────────────────────────────────────────
# Opcional — si no está configurado, la fuente se omite silenciosamente
GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxxxxx
GITHUB_USERNAME=tu_usuario_github
GITHUB_MAX_REPOS=10

# ── HUGGINGFACE PROFILE ────────────────────────────────────────────────────
# Opcional — no requiere token para perfiles públicos
HF_USERNAME=tu_usuario_hf

# ── BÚSQUEDA WEB ───────────────────────────────────────────────────────────
# DuckDuckGo no requiere configuración
# Tavily es el fallback — opcional
TAVILY_API_KEY=tvly-xxxxxxxxxxxxxxxxxxxx
```

### Variables requeridas vs opcionales

| Variable | Requerida | Default si falta |
|---|---|---|
| `MODEL_PROVIDER` | Sí | — |
| `HF_API_TOKEN` | Solo si `MODEL_PROVIDER=huggingface` | — |
| `CHROMA_HOST` | Sí | — |
| `MIN_SCORE` | No | `60` |
| `MAX_SCORE` | No | `90` |
| `GITHUB_TOKEN` | No | fuente omitida |
| `GITHUB_USERNAME` | No | fuente omitida |
| `HF_USERNAME` | No | fuente omitida |
| `TAVILY_API_KEY` | No | fallback desactivado |

---

## 4. docker-compose.yml

```yaml
# docker/docker-compose.yml

services:

  api:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    container_name: job-agent-api
    ports:
      - "8080:8080"
    volumes:
      - ../data:/app/data          # CVs y estado de ingesta
    env_file:
      - ../.env
    depends_on:
      chroma:
        condition: service_healthy
      ollama:
        condition: service_healthy
    restart: unless-stopped
    networks:
      - job-agent-net

  chroma:
    image: chromadb/chroma:latest
    container_name: job-agent-chroma
    volumes:
      - chroma_data:/chroma/chroma
    environment:
      - CHROMA_SERVER_AUTH_CREDENTIALS_PROVIDER=none
      - ANONYMIZED_TELEMETRY=false
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/api/v1/heartbeat"]
      interval: 10s
      timeout: 5s
      retries: 5
    restart: unless-stopped
    networks:
      - job-agent-net

  ollama:
    image: ollama/ollama:latest
    container_name: job-agent-ollama
    volumes:
      - ollama_models:/root/.ollama
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:11434/api/tags"]
      interval: 15s
      timeout: 10s
      retries: 5
    restart: unless-stopped
    networks:
      - job-agent-net

volumes:
  chroma_data:
  ollama_models:

networks:
  job-agent-net:
    driver: bridge
```

### GPU en desarrollo

Para habilitar GPU en el contenedor Ollama (solo en desarrollo):

```yaml
# Agregar bajo el servicio ollama en docker-compose.yml
  ollama:
    # ... resto de la config ...
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

Esto no va en el `docker-compose.yml` base — va en un `docker-compose.override.yml`
que solo existe en el entorno de desarrollo y no se commitea.

```yaml
# docker/docker-compose.override.yml — solo en desarrollo, no commitear

services:
  ollama:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
```

Docker Compose aplica automáticamente el override si existe en el mismo directorio.
En Raspberry Pi el archivo no existe — Ollama corre en CPU sin configuración extra.

---

## 5. Dockerfile

```dockerfile
# docker/Dockerfile

FROM python:3.11-slim

# Metadatos
LABEL maintainer="Gastón Blanco"
LABEL project="job_agent"

# Variables de build
WORKDIR /app

# Dependencias del sistema — solo las necesarias
# pdfplumber requiere pdfminer que necesita libgs
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ghostscript \
    && rm -rf /var/lib/apt/lists/*

# Dependencias Python — capa separada para aprovechar cache
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Código fuente
COPY app/        ./app/
COPY connectors/ ./connectors/
COPY scripts/    ./scripts/

# data/ se monta como volumen — no se copia al build
# El directorio data/cv/ debe existir antes de correr el contenedor

# Puerto de la API
EXPOSE 8080

# Punto de entrada
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8080", "--reload"]
```

### `requirements.txt`

```
# API y agente
fastapi==0.111.0
uvicorn[standard]==0.29.0
langgraph==0.2.0
langchain==0.2.0
langchain-ollama==0.1.0
langchain-huggingface==0.0.3
langchain-chroma==0.1.2
chromadb==0.5.0

# LLM y embeddings
huggingface-hub==0.23.0

# Ingesta de fuentes
pdfplumber==0.11.0
PyGithub==2.3.0

# Web search y fetch
duckduckgo-search==6.2.0
tavily-python==0.3.3
httpx==0.27.0
beautifulsoup4==4.12.3

# Validación y utils
pydantic==2.7.0
python-dotenv==1.0.1

# Tests
pytest==8.2.0
pytest-asyncio==0.23.6
```

---

## 6. Comandos de operación

### Primer arranque

```bash
# 1. Clonar el repo y crear el .env
cp .env.example .env
# Editar .env con los valores reales

# 2. Crear carpeta de CVs
mkdir -p data/cv
# Copiar los PDFs o .md a data/cv/

# 3. Levantar los contenedores
docker compose -f docker/docker-compose.yml up -d

# 4. Esperar que Ollama esté listo y descargar el modelo de embeddings
docker exec job-agent-ollama ollama pull nomic-embed-text

# 5. En desarrollo — descargar también el LLM
docker exec job-agent-ollama ollama pull llama3.1:8b

# 6. Correr la ingesta de CVs (y GitHub/HuggingFace si están configurados)
docker exec job-agent-api python scripts/ingest.py

# 7. Verificar chunks cargados
docker exec job-agent-api python scripts/check_chroma.py
```

---

### Operación diaria

```bash
# Levantar
docker compose -f docker/docker-compose.yml up -d

# Bajar
docker compose -f docker/docker-compose.yml down

# Ver logs de la API en tiempo real
docker logs job-agent-api -f

# Ver logs de todos los contenedores
docker compose -f docker/docker-compose.yml logs -f

# Reiniciar solo la API (sin perder datos de Chroma ni modelos de Ollama)
docker compose -f docker/docker-compose.yml restart api
```

---

### Ingesta

```bash
# Ingesta incremental (detecta cambios por hash/fecha)
docker exec job-agent-api python scripts/ingest.py

# Re-ingestar todo desde cero (borra y recarga)
docker exec job-agent-api python scripts/ingest.py --reset

# Ver qué hay en ChromaDB
docker exec job-agent-api python scripts/check_chroma.py

# Testear el agente desde la CLI
docker exec -it job-agent-api python scripts/chat.py
```

---

### Tests

```bash
# Tests unitarios (nodos, sin LLM real — mocks)
docker exec job-agent-api pytest tests/test_nodes.py -v

# Tests de integración (grafo completo — LLM mockeado)
docker exec job-agent-api pytest tests/test_agent.py -v

# Tests de ingesta
docker exec job-agent-api pytest tests/test_ingest.py -v

# Todos los tests
docker exec job-agent-api pytest tests/ -v
```

---

### Healthcheck manual

```bash
# API
curl http://localhost:8080/health

# ChromaDB
curl http://localhost:8000/api/v1/heartbeat   # solo desde dentro de la red Docker
docker exec job-agent-chroma curl http://localhost:8000/api/v1/heartbeat

# Ollama — modelos disponibles
docker exec job-agent-ollama ollama list
```

---

## 7. Dos entornos

La diferencia entre desarrollo y producción es una sola variable: `MODEL_PROVIDER`.

### Desarrollo (Docker + GPU local)

```env
ENVIRONMENT=development
MODEL_PROVIDER=ollama
OLLAMA_BASE_URL=http://job-agent-ollama:11434
OLLAMA_MODEL=llama3.1:8b
```

- Ollama sirve LLM (llama3.1:8b) y embeddings (nomic-embed-text)
- GPU habilitada via `docker-compose.override.yml`
- Inferencia rápida — iteración rápida de prompts

### Producción (Raspberry Pi)

```env
ENVIRONMENT=production
MODEL_PROVIDER=huggingface
HF_API_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx
HF_MODEL=meta-llama/Llama-3.1-8B-Instruct
```

- HuggingFace Inference API sirve el LLM
- Ollama solo sirve embeddings (nomic-embed-text en CPU)
- Sin `docker-compose.override.yml` — Ollama corre sin GPU

**No hay archivo de compose separado por entorno.**
El mismo `docker-compose.yml` corre en ambos.
Lo único que cambia es el `.env`.

---

## 8. Raspberry Pi — consideraciones de producción

### Requisitos mínimos verificados

| Componente | RAM aproximada |
|---|---|
| job-agent-api (FastAPI + LangGraph) | ~150MB |
| job-agent-chroma (ChromaDB + índice) | ~200MB |
| job-agent-ollama (nomic-embed-text cargado) | ~500MB |
| Sistema operativo + overhead Docker | ~600MB |
| **Total** | **~1450MB (~1.5GB)** |

Con 8GB de RAM hay margen amplio. El cuello de botella en Raspberry Pi es
la CPU (inferencia de embeddings) y la red (llamadas a HuggingFace API).

### Latencia esperada en producción

| Operación | Tiempo estimado |
|---|---|
| Embeddings de un chunk (nomic-embed-text en CPU) | ~200ms |
| Llamada a HuggingFace Inference API (LLM) | 3-10s por nodo |
| Request completo ruta "match" (4 nodos LLM) | ~30-50s |
| Request completo ruta "gaps" (3 nodos LLM) | ~20-35s |

La latencia es alta para un agente interactivo, pero para uso personal
(un análisis por oferta, no en tiempo real) es completamente aceptable.

### Swap recomendado

En Raspberry Pi con 8GB, configurar al menos 2GB de swap como colchón:

```bash
# En la Raspberry Pi (fuera de Docker)
sudo dphys-swapfile swapoff
sudo sed -i 's/CONF_SWAPSIZE=.*/CONF_SWAPSIZE=2048/' /etc/dphys-swapfile
sudo dphys-swapfile setup
sudo dphys-swapfile swapon
```

### nomic-embed-text en CPU

El modelo de embeddings corre en CPU en Raspberry Pi.
No necesita configuración especial — Ollama lo detecta automáticamente.
El tiempo de embedding es lento (~200ms por chunk) pero solo ocurre en la
ingesta, no en cada request. En runtime, ChromaDB ya tiene los vectores.

### Modelo de embeddings — carga en frío

Ollama carga `nomic-embed-text` en RAM la primera vez que recibe un request
de embeddings. Después queda cargado mientras el contenedor esté corriendo.

Si el contenedor Ollama se reinicia, el primer request tarda más.
Solucionarlo con un warmup en el startup de la API:

```python
# app/main.py — warmup de embeddings al arrancar

@app.on_event("startup")
async def warmup():
    """Fuerza la carga del modelo de embeddings en Ollama al arrancar la API."""
    try:
        from connectors.rag_cv import get_embeddings
        embeddings = get_embeddings()
        embeddings.embed_query("warmup")
        print("[startup] Modelo de embeddings cargado.")
    except Exception as e:
        print(f"[startup] Warning: warmup falló — {e}")
```

---

## 9. Volúmenes y persistencia

| Volumen | Contenedor | Qué persiste |
|---|---|---|
| `chroma_data` | `job-agent-chroma` | Colección `job_agent_cv` — chunks vectorizados de CVs, GitHub, HF |
| `ollama_models` | `job-agent-ollama` | Modelos descargados — `nomic-embed-text`, `llama3.1:8b` |
| `./data:/app/data` | `job-agent-api` | CVs del usuario + `.ingest_state.json` |

### `./data` — único volumen en el host

`data/` es el único directorio que el usuario toca directamente.
Es donde van los CVs y donde el script de ingesta guarda el estado de hashes.

```
data/
└── cv/
    ├── cv_2024.pdf
    ├── cv_en.pdf
    └── .ingest_state.json   # generado por ingest.py — no editar a mano
```

### Backup de ChromaDB

Para hacer backup del índice vectorial:

```bash
# Backup
docker run --rm \
  -v job_agent_chroma_data:/data \
  -v $(pwd)/backups:/backup \
  alpine tar czf /backup/chroma_backup_$(date +%Y%m%d).tar.gz /data

# Restore
docker run --rm \
  -v job_agent_chroma_data:/data \
  -v $(pwd)/backups:/backup \
  alpine tar xzf /backup/chroma_backup_YYYYMMDD.tar.gz -C /
```

Si el backup no existe o se pierde, correr `ingest.py --reset` reconstruye
el índice desde los archivos en `data/cv/`.

---

## 10. Healthchecks

### API — `GET /health`

```python
# app/main.py

@app.get("/health")
async def health():
    """
    Verifica que la API está operativa y que puede conectarse
    a ChromaDB y Ollama.
    """
    checks = {}

    # ChromaDB
    try:
        chroma_client.heartbeat()
        checks["chroma"] = "ok"
    except Exception as e:
        checks["chroma"] = f"error: {e}"

    # Ollama embeddings
    try:
        embeddings.embed_query("test")
        checks["ollama"] = "ok"
    except Exception as e:
        checks["ollama"] = f"error: {e}"

    status = "ok" if all(v == "ok" for v in checks.values()) else "degraded"
    return {"status": status, "checks": checks}
```

Respuesta esperada cuando todo está bien:

```json
{
  "status": "ok",
  "checks": {
    "chroma": "ok",
    "ollama": "ok"
  }
}
```

### Healthchecks de contenedores en Docker Compose

ChromaDB y Ollama tienen healthchecks en el `docker-compose.yml` (sección 4).
El contenedor `api` espera a que ambos sean `healthy` antes de arrancar
(`depends_on: condition: service_healthy`).

Esto evita el error clásico de "la API arranca antes que ChromaDB".

---

## 11. Decisiones de diseño

| Decisión | Alternativa descartada | Razón |
|---|---|---|
| Un solo `docker-compose.yml` para ambos entornos | Compose separado por entorno | Solo cambia una variable (`MODEL_PROVIDER`) — no justifica duplicar el archivo |
| `docker-compose.override.yml` para GPU | Flags de GPU en el compose principal | El override no existe en Raspberry Pi — Docker lo ignora silenciosamente |
| ChromaDB no expuesto al host | Puerto 8000 mapeado al host | Solo la API necesita acceder a Chroma — exponer al host es superficie de ataque innecesaria |
| Ollama no expuesto al host | Puerto 11434 mapeado al host | Mismo principio — solo la API llama a Ollama |
| Volumen para `data/cv/` en el host | Copiar CVs al build de la imagen | Los CVs cambian sin cambiar el código — no deben estar en la imagen |
| Warmup de embeddings al arrancar | Lazy load en el primer request | El primer request no debería ser lento por culpa de la carga del modelo |
| `depends_on: service_healthy` | `depends_on` sin condición | Sin healthcheck, la API arranca antes que Chroma y falla en el primer request |
| Backup de Chroma via tar en Alpine | Dump de ChromaDB via Python | El volumen Docker es un directorio — tar es más simple y confiable que un dump programático |
| `./data` montado como volumen del host | `data` como volumen Docker anónimo | El usuario necesita poder agregar CVs sin entrar al contenedor |
