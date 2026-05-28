# app/utils.py
# job_agent — helpers compartidos entre nodos.
# Ninguna lógica de negocio aquí — solo utilidades genéricas.

import json
import re


def parsear_json_llm(respuesta: str) -> dict:
    """
    Extrae y parsea el JSON de la respuesta del LLM.

    El LLM no siempre devuelve JSON limpio aunque se le pida explícitamente.
    Esta función maneja los cuatro casos más comunes:

        Caso 1 — JSON limpio:
            {"score": 75}

        Caso 2 — envuelto en markdown:
            ```json
            {"score": 75}
            ```

        Caso 3 — texto antes o después del JSON:
            "Aquí el resultado: {"score": 75} fin"

        Caso 4 — no parseable:
            lanza ValueError con los primeros 200 chars para debug

    Uso:
        resultado = parsear_json_llm(llm_response.content)
    """
    texto = respuesta.strip()

    # Caso 1: respuesta limpia
    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        pass

    # Caso 2: envuelto en markdown ```json ... ``` o ``` ... ```
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", texto, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            pass

    # Caso 3: texto antes/después del JSON — buscar el primer bloque { ... }
    match = re.search(r"\{.*\}", texto, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    # Caso 4: no se pudo parsear
    raise ValueError(
        f"[utils] No se pudo parsear JSON del LLM: {texto[:200]}"
    )


def formatear_chunks(chunks: list) -> str:
    """
    Convierte los chunks recuperados de ChromaDB en texto para el prompt del LLM.
    Agrupa por tipo (cv, github, huggingface) y fuente para mayor legibilidad.

    Formato de cada chunk esperado:
        {"texto": str, "metadata": {"tipo": str, "fuente": str, ...}}
    """
    if not chunks:
        return "(sin contexto disponible)"

    secciones = []
    for chunk in chunks:
        tipo   = chunk.get("metadata", {}).get("tipo", "desconocido").upper()
        fuente = chunk.get("metadata", {}).get("fuente", "desconocido")
        texto  = chunk.get("texto", "").strip()
        if texto:
            secciones.append(f"[{tipo} — {fuente}]\n{texto}")

    return "\n\n---\n\n".join(secciones) if secciones else "(sin contexto disponible)"


def formatear_empresa_info(empresa_info: dict | None) -> str:
    """
    Convierte el dict de empresa_info en texto para el prompt de generar_carta.
    Si empresa_info es None o está vacío, devuelve un texto neutral.
    """
    if not empresa_info:
        return "(no se encontró información de la empresa)"

    lineas = []

    if empresa_info.get("descripcion"):
        lineas.append(f"Descripción: {empresa_info['descripcion']}")
    if empresa_info.get("cultura"):
        lineas.append(f"Cultura: {empresa_info['cultura']}")
    if empresa_info.get("tecnologia"):
        lineas.append(f"Tecnología: {empresa_info['tecnologia']}")
    if empresa_info.get("pros"):
        lineas.append(f"Aspectos positivos: {', '.join(empresa_info['pros'])}")
    if empresa_info.get("contras"):
        lineas.append(f"Puntos de atención: {', '.join(empresa_info['contras'])}")

    return "\n".join(lineas) if lineas else "(información de empresa incompleta)"
