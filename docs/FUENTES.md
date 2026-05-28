# Job Match Agent — Fuentes de datos
## Gastón Blanco · job_agent

> **Documento vivo.** Se actualiza cuando se agregan fuentes o cambia la estrategia de ingesta.
> Última actualización: Mayo 2026 — documento inicial, pre-código.

---

## Índice

1. [Principio general](#1-principio-general)
2. [Fuente 1 — CVs en PDF o Markdown](#2-fuente-1-cvs-en-pdf-o-markdown)
3. [Fuente 2 — GitHub (repos públicos)](#3-fuente-2-github-repos-publicos)
4. [Fuente 3 — HuggingFace (modelos y spaces)](#4-fuente-3-huggingface-modelos-y-spaces)
5. [Fuente 4 — Oferta de trabajo](#5-fuente-4-oferta-de-trabajo)
6. [Fuente 5 — Información de empresa](#6-fuente-5-informacion-de-empresa)
7. [Qué NO es fuente de datos](#7-que-no-es-fuente-de-datos)
8. [Agregar un CV nuevo](#8-agregar-un-cv-nuevo)

---

## 1. Principio general

Este agente tiene cinco fuentes, con ciclos de vida completamente distintos:

| Fuente | Dónde vive | Cuándo se carga | Se persiste |
|---|---|---|---|
| CVs del usuario | `data/cv/` → ChromaDB | Al correr `ingest.py` | Sí — vectorizado en ChromaDB |
| GitHub repos | API GitHub → ChromaDB | Al correr `ingest.py` | Sí — vectorizado en ChromaDB |
| HuggingFace profile | API HF → ChromaDB | Al correr `ingest.py` | Sí — vectorizado en ChromaDB |
| Oferta de trabajo | Input del request | En cada request | No |
| Info de empresa | Web search en runtime | Solo si score ≥ MIN_SCORE | No |

**Regla de diseño:** solo se persiste lo que cambia poco y se consulta muchas veces.
CVs, repos y profile de HF cambian raramente y se consultan en cada análisis — van a ChromaDB.
La oferta y la empresa cambian en cada request — se procesan en el momento.

**Por qué sumar GitHub y HuggingFace:**
Un CV acotado puede no reflejar todo el perfil técnico real.
Los repos públicos con estrellas y los spaces/modelos en HF son evidencia
concreta de trabajo real — complementan y enriquecen lo que dice el CV.

---

## 2. Fuente 1 — CVs en PDF o Markdown

### Ubicación

```
data/cv/
├── cv_2024.pdf          # formato preferido
├── cv_en.pdf            # versión en inglés si existe
├── cv_2024.md           # alternativa si el PDF da problemas
└── *.(pdf|md)           # cualquier archivo que el usuario agregue
```

Se soportan dos formatos: **PDF** (preferido) y **Markdown** (fallback).
El nombre del archivo se usa como metadato `fuente` — usar nombres descriptivos.

**Cuándo usar Markdown en lugar de PDF:**
- El PDF es un scan sin texto seleccionable y no hay herramienta de OCR disponible
- El PDF tiene un layout tan complejo que pdfplumber extrae texto mezclado
- Se quiere ingestar un CV redactado directamente en texto (más rápido de mantener)

El agente no hace distinción entre ambos formatos durante el retrieval —
ambos producen el mismo tipo de chunks con la misma metadata.

---

### Extracción de texto — pdfplumber (PDF) o lectura directa (Markdown)

**Para PDF** — se usa `pdfplumber` (no `pypdf`) por su mejor manejo de layouts:

| Caso | pypdf | pdfplumber |
|---|---|---|
| CV simple (una columna) | ✅ funciona | ✅ funciona |
| CV con dos columnas | ❌ mezcla el texto | ✅ respeta el orden |
| CV con tablas (skills, idiomas) | ❌ pierde estructura | ✅ extrae fila por fila |
| CV escaneado (imagen) | ❌ texto vacío | ❌ texto vacío — usar .md como alternativa |

```python
# Extracción PDF en scripts/ingest.py
import pdfplumber

with pdfplumber.open(path) as pdf:
    for num_pagina, pagina in enumerate(pdf.pages):
        texto = pagina.extract_text()
        if texto and texto.strip():
            # chunking y vectorización de esta página
```

**Para Markdown** — lectura directa del archivo:

```python
# Extracción Markdown en scripts/ingest.py
with open(path, "r", encoding="utf-8") as f:
    texto = f.read()
# Se trata como una sola "página" — el chunking lo divide
```

Los archivos Markdown no tienen número de página — el campo `pagina` en la
metadata queda como `None` para este formato.

---

### Chunking

`RecursiveCharacterTextSplitter` — mismo para PDF y Markdown.

| Parámetro | Valor | Razón |
|---|---|---|
| `chunk_size` | 400 | CVs son densos — chunks pequeños dan más precisión en retrieval |
| `chunk_overlap` | 40 | Evita cortar una experiencia laboral a mitad |
| Separadores | `["\n\n", "\n", ". ", " "]` | Tanto CVs como Markdown usan saltos de línea como estructura |

---

### Metadata por chunk

```python
{
    "tipo"    : "cv",
    "fuente"  : "cv_2024",   # nombre del archivo sin extensión
    "formato" : "pdf",       # "pdf" | "md"
    "pagina"  : 2,           # página del PDF (base 1) — None para .md
    "chunk"   : 3            # índice del chunk dentro del archivo (base 0)
}
```

---

### Colección ChromaDB

| Parámetro | Valor |
|---|---|
| Nombre de colección | `job_agent_cv` |
| Métrica de distancia | cosine |
| Embeddings | `nomic-embed-text` via Ollama |

Colección separada del rag_bot (`gaston_rag`).
El rag_bot puede seguir corriendo en paralelo sin interferencia.

---

### Retrieval

| Parámetro | Valor | Razón |
|---|---|---|
| Método | MMR | Evita que un solo CV domine todos los resultados si hay varios |
| `k` | 6 | Suficiente contexto sin saturar el prompt |
| `fetch_k` | 20 | Pool de candidatos antes de aplicar diversidad |
| `lambda_mult` | 0.7 | Más relevancia que diversidad |

**Query enriquecida:**

```python
query = f"{rol} {' '.join(requisitos[:5])} experiencia profesional"
```

---

### Ingesta incremental

`scripts/ingest.py` detecta cambios por hash MD5.

```
Archivo nuevo        → vectorizar e insertar en ChromaDB
Archivo modificado   → borrar chunks viejos + re-vectorizar
Archivo eliminado    → borrar chunks de ChromaDB
Archivo sin cambios  → skip
```

El estado de hashes se guarda en `data/cv/.ingest_state.json`.

---

## 3. Fuente 2 — GitHub (repos públicos)

### Por qué GitHub

El CV puede estar acotado en experiencia — hay proyectos reales que no entran
o se mencionan muy brevemente. Los repos públicos con estrellas son la evidencia
más concreta de trabajo técnico real: stack usado, tipo de problemas resueltos,
calidad de documentación.

### Qué se trae

**Prioridad 1 — repos con estrellas propias (starred por el usuario):**
Repos que el propio usuario marcó con estrella, lo que indica que los considera
representativos o relevantes.

```python
# GET /user/starred — requiere token con scope public_repo
```

**Prioridad 2 — repos pinneados (si starred no está disponible):**
Si la API no devuelve repos starred (token sin scope o sin estrellas),
se usan los repos pinneados del perfil público.

```python
# GET /users/{username}/repos?type=public&sort=updated
# Filtrar por: has_pages=True o description no vacía o topics no vacíos
# Los repos pinneados no tienen endpoint directo en REST — se infieren
# de los más recientes con más estrellas propias
```

**Fallback — si GitHub no está configurado:**
Si `GITHUB_TOKEN` o `GITHUB_USERNAME` no están en `.env`, la fuente se omite
silenciosamente. El agente funciona solo con los CVs.

---

### Qué se extrae de cada repo

No se vectoriza el código fuente — es demasiado voluminoso y de baja densidad
semántica para matching de CV. Se vectoriza la **descripción del proyecto**:

```python
{
    "nombre"      : str,   # nombre del repo
    "descripcion" : str,   # description del repo en GitHub
    "readme"      : str,   # primeros 500 caracteres del README (si existe)
    "topics"      : list,  # tags del repo (["python", "fastapi", "docker"])
    "lenguajes"   : list,  # lenguajes detectados por GitHub
    "estrellas"   : int,   # número de estrellas del repo
    "url"         : str    # URL del repo para referencia
}
```

El texto que se vectoriza es la concatenación de descripción + topics + inicio del README.
Esto captura el "qué hace" y "con qué tecnología" del proyecto.

---

### Metadata por chunk

```python
{
    "tipo"      : "github",
    "fuente"    : "nombre_del_repo",
    "url"       : "https://github.com/usuario/repo",
    "estrellas" : 12,
    "chunk"     : 0         # usualmente un solo chunk por repo
}
```

---

### Colección ChromaDB

Los chunks de GitHub van a la **misma colección** `job_agent_cv`.
El campo `tipo` permite filtrar si hace falta, pero en retrieval se mezclan
intencionalmente — el agente debe poder relacionar experiencia del CV
con proyectos de GitHub en el mismo contexto.

---

### Configuración

```env
# .env
GITHUB_TOKEN=ghp_xxxxxxxxxxxx    # token con scope public_repo (read-only)
GITHUB_USERNAME=gaston_blanco     # nombre de usuario en GitHub
GITHUB_MAX_REPOS=10               # máximo de repos a ingestar (default: 10)
```

---

### Ingesta incremental

La ingesta de GitHub detecta cambios por `updated_at` del repo.
Si un repo no cambió desde la última ingesta, se skipea.

---

## 4. Fuente 3 — HuggingFace (modelos y spaces)

### Por qué HuggingFace

Si el usuario tiene modelos o spaces publicados en HF, son evidencia directa
de trabajo con ML — más concreto que mencionar "experiencia en ML" en el CV.
Un modelo publicado con una buena descripción en HF habla por sí solo.

---

### Qué se trae

**Modelos propios del usuario:**

```python
# GET https://huggingface.co/api/models?author={username}
```

**Spaces propios del usuario:**

```python
# GET https://huggingface.co/api/spaces?author={username}
```

**Si el usuario no tiene modelos ni spaces públicos:**
La fuente se omite silenciosamente. No es un error.

---

### Qué se extrae de cada modelo o space

```python
{
    "nombre"      : str,   # nombre del modelo/space
    "descripcion" : str,   # descripción en HF
    "tags"        : list,  # ["text-classification", "pytorch", "transformers"]
    "pipeline"    : str,   # tipo de tarea si aplica ("text-generation", etc.)
    "likes"       : int,   # número de likes en HF
    "url"         : str    # URL del modelo/space
}
```

El README completo de HF puede ser muy largo — se toman los primeros 600
caracteres para no saturar el chunk.

---

### Metadata por chunk

```python
{
    "tipo"   : "huggingface",
    "fuente" : "nombre_del_modelo",
    "subtipo": "model",          # "model" | "space"
    "url"    : "https://huggingface.co/usuario/modelo",
    "likes"  : 5,
    "chunk"  : 0
}
```

---

### Configuración

```env
# .env
HF_USERNAME=gaston_blanco   # nombre de usuario en HuggingFace
                             # no requiere token para perfiles públicos
```

---

## 5. Fuente 4 — Oferta de trabajo

### Dos modos de input

**Modo texto:** el usuario pega el texto de la oferta directamente.

```json
POST /analyze
{
  "oferta_texto": "We are looking for a Senior Python Developer..."
}
```

**Modo URL:** el usuario pasa la URL de la oferta. El agente hace fetch.

```json
POST /analyze
{
  "oferta_url": "https://www.linkedin.com/jobs/view/..."
}
```

Si se pasan los dos, `oferta_url` tiene prioridad.
Si el fetch falla, se cae a `oferta_texto` como fallback.

---

### Fetch de URL — nodo `parse_oferta`

1. `httpx.get(url)` con timeout de 10s y headers de browser
2. `beautifulsoup4` extrae el texto limpio
3. Se trunca a 3000 caracteres

**Limitaciones conocidas:**

| Sitio | Comportamiento esperado |
|---|---|
| LinkedIn | Requiere login — pegar texto manualmente |
| InfoJobs | Funciona en la mayoría de los casos |
| Páginas con JS rendering | Texto puede llegar vacío — pegar texto manualmente |

---

### Estructura extraída por el LLM

```python
{
  "rol"              : str,    # título del puesto
  "empresa"          : str,    # nombre de la empresa
  "sector"           : str,    # rubro/industria inferido de la oferta
  "nivel"            : str,    # "junior" | "semi-senior" | "senior" | "lead" | "desconocido"
  "idioma"           : str,    # "es" | "en" | "pt" — idioma detectado
  "stack_requerido"  : list,   # tecnologías explícitamente requeridas
  "stack_deseable"   : list,   # tecnologías nice-to-have
  "requisitos"       : list,   # habilidades requeridas (hard + soft skills)
  "nice_to_have"     : list,   # habilidades deseables no técnicas
  "beneficios"       : list,   # lo que ofrece la empresa — [] si no lo menciona
  "modalidad"        : str,    # "remoto" | "presencial" | "híbrido" | "desconocido"
  "descripcion"      : str     # resumen de 2-3 oraciones del rol
}
```

Si el LLM no puede extraer un campo, queda como `None` o lista vacía — nunca se inventa.

---

## 6. Fuente 5 — Información de empresa

Solo se activa cuando `score ∈ [MIN_SCORE, MAX_SCORE]` y `fuera_de_rubro=False`.

### Búsqueda web

**Provider primario: DuckDuckGo** — sin API key, liviano, funciona en Raspberry Pi.
**Fallback: Tavily API** — si DuckDuckGo devuelve menos de 3 resultados.

Dos búsquedas por request:

```python
query_1 = f'"{empresa}" empresa tecnología cultura trabajo'
query_2 = f'"{empresa}" {rol} reviews glassdoor opiniones'
```

### Estructura sintetizada

```python
{
  "descripcion" : str,
  "cultura"     : str,
  "tecnologia"  : str,
  "pros"        : list,
  "contras"     : list,
  "fuentes"     : list
}
```

Esta información no se cachea — cada request hace una búsqueda nueva.

---

## 7. Qué NO es fuente de datos

**El rag_bot (`gaston_rag` en ChromaDB):**
Colección separada. Mezclar el perfil narrativo del rag_bot con el CV técnico
contaminaría el retrieval.

**LinkedIn del usuario:**
No se scrappea el perfil propio. El CV en PDF o Markdown es la fuente de verdad.

**Código fuente de GitHub:**
Se vectoriza la descripción del proyecto, no el código. El código fuente es
demasiado voluminoso y de baja densidad semántica para matching de CV.

---

## 8. Agregar un CV nuevo

**En PDF:**
1. Copiar el PDF a `data/cv/` con nombre descriptivo: `cv_2025.pdf`
2. Correr `scripts/ingest.py`

**En Markdown:**
1. Crear el archivo en `data/cv/` con extensión `.md`: `cv_2025.md`
2. Correr `scripts/ingest.py`

```bash
# Ingesta incremental
docker compose -f docker/docker-compose.yml exec api python scripts/ingest.py

# Re-ingestar todo desde cero (incluye GitHub y HuggingFace)
docker compose -f docker/docker-compose.yml exec api python scripts/ingest.py --reset

# Verificar chunks cargados por fuente
docker compose -f docker/docker-compose.yml exec api python scripts/check_chroma.py
```

`check_chroma.py` lista todas las fuentes (`tipo` + `fuente`) y el número de chunks.
Útil para verificar que GitHub y HuggingFace se ingirieron correctamente.
