# Job Match Agent — Modelo e Inferencia
## Gastón Blanco · job_agent

> **Documento vivo.** Se actualiza cuando cambian prompts, parámetros o el modelo base.
> Última actualización: Mayo 2026 — documento inicial, pre-código.

---

## Índice

1. [Modelo base](#1-modelo-base)
2. [Dos entornos, mismo modelo](#2-dos-entornos-mismo-modelo)
3. [Parámetros de inferencia](#3-parametros-de-inferencia)
4. [Prompts por nodo](#4-prompts-por-nodo)
5. [Estrategia de outputs estructurados](#5-estrategia-de-outputs-estructurados)
6. [Embeddings](#6-embeddings)
7. [Estimación de tokens por request](#7-estimacion-de-tokens-por-request)
8. [Decisiones de diseño](#8-decisiones-de-diseno)

---

## 1. Modelo base

**Llama 3.1 8B**

Razones de elección:

- Entra en 8GB de RAM — restricción de producción en Raspberry Pi
- Suficientemente capaz para razonamiento estructurado en ES y EN
- Disponible en HuggingFace Inference API sin necesidad de GPU propia
- Disponible via Ollama para desarrollo local con GPU

El modelo no cambia entre entornos — solo cambia cómo se invoca.
Esto garantiza que el comportamiento en desarrollo sea representativo de producción.

---

## 2. Dos entornos, mismo modelo

La variable de entorno `MODEL_PROVIDER` determina cómo se llama al LLM.
El código de cada nodo no cambia — el cambio es transparente a nivel de conector.

```
MODEL_PROVIDER=ollama        → llama3.1:8b via Ollama (desarrollo, GPU local)
MODEL_PROVIDER=huggingface   → meta-llama/Llama-3.1-8B-Instruct via HF API (producción)
```

### Conector Ollama (desarrollo)

```python
# app/config.py — inicialización del LLM según provider

from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEndpoint

def get_llm():
    provider = os.getenv("MODEL_PROVIDER", "ollama")

    if provider == "ollama":
        return ChatOllama(
            model    = os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            base_url = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
        )

    if provider == "huggingface":
        return HuggingFaceEndpoint(
            repo_id          = os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct"),
            huggingfacehub_api_token = os.getenv("HF_API_TOKEN"),
            task             = "text-generation",
        )

    raise ValueError(f"MODEL_PROVIDER desconocido: {provider}")
```

El LLM se inicializa una vez al arrancar la API — no en cada request.
Todos los nodos reciben la misma instancia via `app/config.py`.

---

## 3. Parámetros de inferencia

Parámetros comunes a todos los nodos salvo donde se indica lo contrario.

| Parámetro | Valor | Razón |
|---|---|---|
| `temperature` | 0.2 | Outputs consistentes y reproducibles — no queremos variabilidad en evaluaciones |
| `max_tokens` | 1500 | Suficiente para cualquier output del agente — la carta es el más largo |
| `top_p` | 0.9 | Pequeña ventana de sampling para no ser completamente determinístico |

**Excepción — `generar_carta`:**

| Parámetro | Valor | Razón |
|---|---|---|
| `temperature` | 0.5 | La carta necesita algo de variedad y naturalidad — 0.2 produce texto muy plano |
| `max_tokens` | 1500 | Igual que el resto |

**Por qué `temperature=0.2` y no 0:**
`temperature=0` es completamente determinístico — el mismo input siempre produce
el mismo output. Para evaluaciones y análisis eso es deseable.
`temperature=0.2` agrega una mínima variación que ayuda cuando el modelo
tiene que razonar sobre ambigüedades (una oferta mal redactada, un CV con gaps
difíciles de categorizar). En Llama 3.1, `temperature=0` a veces produce
respuestas más cortas de lo esperado en tareas de análisis.

---

## 4. Prompts por nodo

Cada nodo tiene su propio prompt. Los prompts se guardan en `app/nodes/` junto
al código del nodo — no en un archivo central.

**Reglas de diseño de prompts:**

1. El system prompt define el rol y el formato de output esperado
2. El user prompt contiene los datos del estado — nunca instrucciones
3. El output siempre se pide en JSON — se parsea en el nodo
4. El idioma se pasa como instrucción explícita en el system prompt
5. Si un campo no tiene información suficiente, se instruye al LLM a devolver
   `null` o lista vacía — nunca inventar

---

### `parse_oferta`

**Tarea:** extraer estructura de la oferta y detectar idioma y sector.

```python
SYSTEM = """
Eres un extractor de información de ofertas de trabajo.
Tu tarea es analizar el texto de una oferta y devolver un JSON con la
estructura exacta que se te indica. No agregues campos extra.

Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown, sin ```json.

Si un campo no está presente en la oferta, usa null o lista vacía [].
Detecta el idioma del texto y responde siempre en ese mismo idioma.
"""

USER = """
Extrae la información de esta oferta de trabajo:

{oferta_texto}

Devuelve este JSON exacto:
{{
  "rol"             : "string — título del puesto",
  "empresa"         : "string — nombre de la empresa",
  "sector"          : "string — rubro/industria inferido (tech, fintech, salud, retail, etc.)",
  "nivel"           : "junior | semi-senior | senior | lead | desconocido",
  "idioma"          : "es | en | pt",
  "stack_requerido" : ["tecnologías explícitamente requeridas"],
  "stack_deseable"  : ["tecnologías nice-to-have"],
  "requisitos"      : ["habilidades requeridas — hard y soft skills"],
  "nice_to_have"    : ["habilidades deseables no técnicas"],
  "beneficios"      : ["lo que ofrece la empresa — [] si no lo menciona"],
  "modalidad"       : "remoto | presencial | híbrido | desconocido",
  "descripcion"     : "string — resumen de 2-3 oraciones del rol"
}}
"""
```

**Notas de implementación:**
- Si el fetch de URL falló y `oferta_texto` es muy corto (< 100 chars), el nodo
  devuelve `error` antes de llamar al LLM
- El campo `idioma` se valida post-parseo — si el LLM devuelve algo distinto
  a `"es"`, `"en"` o `"pt"`, se defaultea a `"es"`

---

### `evaluar_match`

**Tarea:** comparar el perfil del usuario (chunks del CV + GitHub + HF) contra
la oferta y producir un score con justificación. Detectar si la empresa está
fuera del rubro del perfil.

Este es el nodo más crítico — el prompt tiene que ser explícito sobre qué
significa cada rango de score y cómo detectar fuera de rubro.

```python
SYSTEM = """
Eres un evaluador experto en matching de perfiles técnicos con ofertas de trabajo.
Tu tarea es analizar qué tan bien se ajusta el perfil de un candidato a una oferta.

Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown, sin ```json.

Idioma de respuesta: {idioma}

Criterios de scoring (0-100):
- 90-100: el perfil excede claramente los requisitos del puesto
- 70-89:  match muy bueno — el perfil cubre casi todos los requisitos
- 60-69:  match aceptable — hay gaps menores o áreas a desarrollar
- 40-59:  match parcial — faltan requisitos importantes
- 0-39:   match bajo — el perfil no cubre los requisitos core del puesto

Criterios de fuera_de_rubro:
Un puesto está fuera del rubro si la empresa opera en un sector donde
el perfil técnico del candidato no tiene aplicación real.
Ejemplos: candidato ML/Python → empresa de importación de commodities.
NO es fuera de rubro si la empresa de otro sector busca perfiles tech:
candidato ML/Python → banco que busca ML engineer es VÁLIDO.
"""

USER = """
OFERTA:
Rol: {rol}
Empresa: {empresa}
Sector declarado: {sector}
Nivel: {nivel}
Stack requerido: {stack_requerido}
Stack deseable: {stack_deseable}
Requisitos: {requisitos}
Descripción: {descripcion}

PERFIL DEL CANDIDATO:
{chunks_formateados}

Evalúa el match y devuelve este JSON exacto:
{{
  "score"               : 0-100,
  "fuera_de_rubro"      : true | false,
  "razon_fuera_de_rubro": "string — solo si fuera_de_rubro es true, sino null",
  "justificacion"       : "string — razonamiento del score en 3-5 oraciones",
  "matches"             : ["lista de lo que el perfil cubre bien"],
  "gaps"                : ["lista de requisitos que el perfil no cubre o cubre parcialmente"],
  "excesos"             : ["lista de áreas donde el perfil supera claramente el puesto"]
}}

Si fuera_de_rubro es true, el score puede ser cualquier valor — no se usará
para enrutar al candidato, solo para registro.
"""
```

**Cómo se formatean los chunks:**

```python
def formatear_chunks(chunks: list) -> str:
    """
    Convierte los chunks recuperados de ChromaDB en texto legible para el prompt.
    Agrupa por tipo (cv, github, huggingface) y fuente.
    """
    secciones = []

    for chunk in chunks:
        tipo   = chunk["metadata"].get("tipo", "desconocido")
        fuente = chunk["metadata"].get("fuente", "desconocido")
        texto  = chunk["texto"]
        secciones.append(f"[{tipo.upper()} — {fuente}]\n{texto}")

    return "\n\n---\n\n".join(secciones)
```

---

### `buscar_empresa`

**Tarea:** sintetizar los resultados de búsqueda web en información estructurada
sobre la empresa.

```python
SYSTEM = """
Eres un analista que sintetiza información de fuentes web sobre empresas.
Tu tarea es extraer información útil para alguien que está evaluando si postularse.

Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown, sin ```json.

Idioma de respuesta: {idioma}

Si no encontraste información suficiente sobre un campo, usa
"No se encontró información" — nunca inventes datos.
"""

USER = """
Empresa: {empresa}
Rol evaluado: {rol}

Resultados de búsqueda:
{resultados_formateados}

Sintetiza en este JSON exacto:
{{
  "descripcion" : "string — qué hace la empresa en 2-3 oraciones",
  "cultura"     : "string — valores y forma de trabajo si se encontró info",
  "tecnologia"  : "string — stack tecnológico público si se mencionó",
  "pros"        : ["señales positivas — crecimiento, cultura, tech interesante"],
  "contras"     : ["señales de alerta — reviews negativas, inestabilidad, etc."],
  "fuentes"     : ["URLs consultadas"]
}}
"""
```

---

### `generar_carta`

**Tarea:** generar una carta de motivación personalizada que mencione información
específica de la empresa y conecte la experiencia del CV con los requisitos.

Es el único nodo con `temperature=0.5` — la carta debe sonar natural y humana.

```python
SYSTEM = """
Eres un redactor experto en cartas de motivación para posiciones técnicas.
Tu tarea es escribir una carta de motivación convincente, personal y específica.

La carta debe:
- Mencionar información concreta de la empresa (demuestra investigación real)
- Conectar explícitamente la experiencia del candidato con los requisitos del puesto
- Sonar humana y natural — no corporativa ni genérica
- Tener entre 3 y 4 párrafos
- NO incluir datos de contacto ni fecha — eso lo agrega el candidato

Escribe ÚNICAMENTE la carta, sin explicación ni comentarios adicionales.
Idioma: {idioma}
"""

USER = """
PUESTO:
Rol: {rol}
Empresa: {empresa}
Nivel: {nivel}
Stack requerido: {stack_requerido}
Descripción del rol: {descripcion}
Beneficios mencionados: {beneficios}

INFORMACIÓN DE LA EMPRESA:
{empresa_info_formateada}

PERFIL DEL CANDIDATO (fragmentos relevantes):
{chunks_formateados}

ANÁLISIS DE MATCH:
Matches principales: {matches}
Score: {score}/100

Escribe la carta de motivación.
"""
```

**Por qué se incluyen `beneficios` en el prompt de la carta:**
Si la empresa ofrece algo específico (trabajo remoto, capacitación, equity),
mencionarlo en la carta muestra que el candidato leyó la oferta con atención —
es una señal de interés genuino.

---

### `explicar_gaps`

**Tarea:** explicar por qué el perfil no alcanza el umbral mínimo y qué tendría
que desarrollar el candidato para postularse en el futuro.

```python
SYSTEM = """
Eres un orientador de carrera técnica.
Tu tarea es analizar por qué un perfil no alcanza los requisitos de una oferta
y proponer acciones concretas para cerrar esas brechas.

Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown, sin ```json.
Sé constructivo y específico — no solo listar problemas, también sugerir soluciones.

Idioma de respuesta: {idioma}
"""

USER = """
OFERTA:
Rol: {rol}
Empresa: {empresa}
Nivel: {nivel}
Stack requerido: {stack_requerido}
Requisitos: {requisitos}

EVALUACIÓN:
Score: {score}/100
Gaps identificados: {gaps}
Matches existentes: {matches}

Analiza los gaps y devuelve este JSON exacto:
{{
  "resumen"        : "string — por qué no alcanza el umbral en 2-3 oraciones",
  "gaps_criticos"  : ["requisitos del puesto sin ninguna cobertura en el perfil"],
  "gaps_parciales" : ["requisitos con cobertura incompleta — hay algo pero no es suficiente"],
  "como_cerrarlos" : [
    {{
      "gap"       : "nombre del gap",
      "accion"    : "qué estudiar o practicar",
      "tiempo"    : "estimación realista de tiempo para cerrarlo"
    }}
  ]
}}
"""
```

---

### `explicar_over_qual`

**Tarea:** explicar por qué el perfil supera el puesto y cuándo podría tener
sentido postularse igual.

```python
SYSTEM = """
Eres un orientador de carrera técnica.
Tu tarea es analizar por qué un perfil está sobre-calificado para una oferta
y evaluar si tiene sentido postularse de todas formas.

Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown, sin ```json.
Sé honesto pero constructivo — hay casos donde postularse igual tiene sentido.

Idioma de respuesta: {idioma}
"""

USER = """
OFERTA:
Rol: {rol}
Empresa: {empresa}
Nivel: {nivel}
Stack requerido: {stack_requerido}
Beneficios: {beneficios}

EVALUACIÓN:
Score: {score}/100
Excesos identificados: {excesos}
Matches: {matches}

Analiza la sobre-calificación y devuelve este JSON exacto:
{{
  "resumen"          : "string — por qué supera el puesto en 2-3 oraciones",
  "excesos_criticos" : ["áreas donde el perfil excede claramente al puesto"],
  "riesgos"          : ["por qué podría no funcionar — aburrimiento, sueldo bajo, etc."],
  "excepciones"      : "string — cuándo postularse igual tendría sentido (empresa muy buena,
                         aprendizaje específico, transición de industria, etc.)"
}}
"""
```

---

### `explicar_fuera_de_rubro`

**Tarea:** explicar por qué la empresa no pertenece al rubro del perfil del
candidato, y si vale la pena postularse de todas formas.

```python
SYSTEM = """
Eres un orientador de carrera técnica.
Tu tarea es explicar por qué una oferta de trabajo no corresponde al rubro
profesional del candidato.

Responde ÚNICAMENTE con el JSON. Sin explicación, sin markdown, sin ```json.

Idioma de respuesta: {idioma}
"""

USER = """
OFERTA:
Rol: {rol}
Empresa: {empresa}
Sector de la empresa: {sector}

EVALUACIÓN:
Razón detectada: {razon_fuera_de_rubro}
Perfil del candidato (fragmentos): {chunks_formateados}

Analiza el desajuste y devuelve este JSON exacto:
{{
  "resumen"     : "string — por qué la empresa/rol no corresponde al rubro del perfil",
  "sector_oferta"   : "string — en qué sector opera la empresa",
  "sector_perfil"   : "string — en qué sector(es) está orientado el perfil",
  "podria_aplicar"  : true | false,
  "razon_aplicar"   : "string — si podria_aplicar=true, por qué podría tener sentido.
                       Si false, null."
}}
"""
```

**`podria_aplicar`:** en algunos casos una empresa fuera del rubro puede seguir
siendo válida. Ejemplo: empresa de logística que busca ML engineer para optimizar
rutas — es fuera del sector tech pero el trabajo es técnico. El LLM evalúa ese
matiz.

---

## 5. Estrategia de outputs estructurados

Todos los nodos que usan LLM esperan un JSON como respuesta.
El LLM no siempre responde JSON limpio — a veces agrega texto antes o después,
o envuelve en markdown (` ```json ... ``` `).

**Patrón de parseo robusto aplicado en todos los nodos:**

```python
import json
import re

def parsear_json_llm(respuesta: str) -> dict:
    """
    Extrae y parsea el JSON de la respuesta del LLM.
    Maneja los casos más comunes de formato sucio.
    """
    texto = respuesta.strip()

    # Caso 1: respuesta limpia — el LLM respetó la instrucción
    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        pass

    # Caso 2: envuelto en markdown ```json ... ```
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", texto, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Caso 3: hay texto antes o después del JSON — buscar el primer { ... }
    match = re.search(r"\{.*\}", texto, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Caso 4: no se pudo parsear — el nodo maneja el error
    raise ValueError(f"No se pudo parsear JSON de la respuesta del LLM: {texto[:200]}")
```

Este helper vive en `app/utils.py` y se importa en todos los nodos que parsean JSON.

---

## 6. Embeddings

Los embeddings son independientes del proveedor de LLM.
Se usan siempre localmente via Ollama — tanto en desarrollo como en producción.

| Parámetro | Valor |
|---|---|
| Modelo | `nomic-embed-text` |
| Dimensiones | 768 |
| Provider | Ollama (local) |
| Endpoint | `http://ollama:11434` |

**Por qué `nomic-embed-text`:**
- Corre en CPU sin GPU — funciona en Raspberry Pi
- Dimensiones bajas (768 vs 1536 de text-embedding-3-small) — ChromaDB más liviano
- Buena performance en retrieval de texto técnico en ES y EN
- Sin costo — no hay llamadas externas para embeddings

**nomic-embed-text en producción (Raspberry Pi):**
El modelo de embeddings pesa ~250MB en RAM cuando está cargado.
No necesita GPU. Con 8GB de RAM total, convive sin problema con ChromaDB y la API.

---

## 7. Estimación de tokens por request

Estimación por ruta para un request típico. Útil para evaluar costos en HF API
y para ajustar `max_tokens` si hace falta.

### Ruta `"match"` (la más costosa)

| Nodo | Input tokens (approx) | Output tokens (approx) |
|---|---|---|
| `parse_oferta` | 800 (oferta) + 200 (prompt) = 1000 | 300 (JSON) |
| `evaluar_match` | 1200 (chunks) + 400 (oferta) + 300 (prompt) = 1900 | 400 (JSON) |
| `buscar_empresa` | 1500 (resultados web) + 200 (prompt) = 1700 | 300 (JSON) |
| `generar_carta` | 600 (contexto) + 300 (prompt) = 900 | 600 (carta) |
| **Total** | **~5500** | **~1600** |

### Ruta `"gaps"` (más liviana)

| Nodo | Input tokens (approx) | Output tokens (approx) |
|---|---|---|
| `parse_oferta` | ~1000 | ~300 |
| `evaluar_match` | ~1900 | ~400 |
| `explicar_gaps` | 600 (evaluación) + 200 (prompt) = 800 | 400 (JSON) |
| **Total** | **~3700** | **~1100** |

### Ruta `"fuera_de_rubro"` (la más liviana)

| Nodo | Input tokens (approx) | Output tokens (approx) |
|---|---|---|
| `parse_oferta` | ~1000 | ~300 |
| `evaluar_match` | ~1900 | ~200 (sale rápido al detectar fuera_de_rubro) |
| `explicar_fuera_de_rubro` | 400 (contexto) + 200 (prompt) = 600 | 200 (JSON) |
| **Total** | **~3500** | **~700** |

**Nota sobre HuggingFace Inference API:**
El plan gratuito tiene rate limits. Para uso personal (pocas requests por día)
no debería ser un problema. Si se hacen muchas evaluaciones en un día corto,
revisar los límites del plan en `https://huggingface.co/pricing`.

---

## 8. Decisiones de diseño

| Decisión | Alternativa descartada | Razón |
|---|---|---|
| `temperature=0.2` para evaluaciones | `temperature=0` | Temperatura 0 puede producir respuestas muy cortas en Llama 3.1 en tareas de análisis — 0.2 da más robustez |
| `temperature=0.5` solo para carta | Misma temperatura en todos | La carta necesita naturalidad — el análisis necesita consistencia |
| JSON como formato de output | Texto libre + parsing | JSON es parseable de forma fiable — el texto libre requeriría regex frágiles |
| Instrucción de idioma en system prompt | Detectar idioma en el output | Más explícito — el LLM no tiene que inferir el idioma del contexto |
| Prompt system + user separados | Prompt único | LangChain y Ollama manejan mejor los roles separados — más predecible |
| Helper `parsear_json_llm` centralizado | Parseo inline en cada nodo | Los 4 casos de formato sucio aplican a todos los nodos — no repetir |
| `nomic-embed-text` para embeddings | Embeddings via HF API | Sin costo, sin latencia de red, funciona en Raspberry Pi sin GPU |
| Mismos embeddings en desarrollo y producción | Embeddings distintos por entorno | El índice vectorial no es portable entre modelos de embeddings distintos |
| Prompts en el mismo archivo del nodo | Prompts en archivo central | El prompt y la lógica del nodo están acoplados — si cambia uno, cambia el otro |
| `fuera_de_rubro` con `podria_aplicar` | Solo explicar el desajuste | Hay casos válidos (empresa de otro sector buscando ML engineer) — el análisis tiene que capturar ese matiz |
