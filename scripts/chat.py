# scripts/chat.py
# job_agent — CLI para testear el agente pegando una oferta directamente.
# Llama al grafo directamente (sin HTTP) — más rápido para desarrollo.
#
# Uso:
#   docker exec -it job-agent-api python scripts/chat.py
#   docker exec -it job-agent-api python scripts/chat.py --url http://localhost:8080
#   docker exec -it job-agent-api python scripts/chat.py --file /app/data/oferta.md
#
# Comandos durante la sesión:
#   /salir  — termina
#   /ayuda  — muestra comandos disponibles

import sys
import time
import argparse
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv
load_dotenv(ROOT_DIR / ".env")

# ── Helpers de presentación ───────────────────────────────────────────────────

SEP  = "─" * 60
SEP2 = "═" * 60

def sep():   print(SEP)
def sep2():  print(SEP2)

def header():
    sep2()
    print("  job_agent — CLI de testeo")
    print("  Pegá el texto de la oferta y Enter dos veces para analizar.")
    print("  /ayuda para comandos · /salir para terminar")
    sep2()
    print()

def ayuda():
    print()
    print("  Comandos:")
    print("  /salir  — termina la sesión")
    print("  /ayuda  — muestra esta ayuda")
    print()
    print("  Cómo ingresar una oferta:")
    print("  Pegá el texto completo y presioná Enter dos veces (línea vacía).")
    print()

def leer_oferta() -> str:
    """
    Lee líneas hasta encontrar una línea vacía (Enter dos veces).
    Permite pegar ofertas de múltiples líneas cómodamente.
    """
    print("Oferta (Enter dos veces para analizar):")
    lineas = []
    while True:
        try:
            linea = input()
        except EOFError:
            break
        if linea == "" and lineas:
            break
        lineas.append(linea)
    return "\n".join(lineas).strip()


def mostrar_resultado(resultado: dict, tiempo: float):
    """Imprime el resultado del agente de forma legible."""
    sep()

    # Error
    if resultado.get("error"):
        print(f"  ❌ Error en nodo '{resultado.get('error_nodo', '?')}': {resultado['error']}")
        sep()
        return

    ruta  = resultado.get("ruta", "?")
    score = resultado.get("evaluacion", {}).get("score", "?")
    idioma = resultado.get("oferta", {}).get("idioma", "?")

    print(f"  Empresa : {resultado.get('oferta', {}).get('empresa', '?')}")
    print(f"  Rol     : {resultado.get('oferta', {}).get('rol', '?')}")
    print(f"  Idioma  : {idioma}")
    print(f"  Score   : {score}/100")
    print(f"  Ruta    : {ruta}")
    print(f"  Tiempo  : {tiempo:.1f}s")
    sep()

    # Justificación del match (siempre presente salvo fuera_de_rubro)
    justificacion = resultado.get("evaluacion", {}).get("justificacion")
    if justificacion:
        print()
        print("  ANÁLISIS DE MATCH:")
        print(f"  {justificacion}")

    # Ruta: match → empresa + carta
    if ruta == "match":
        empresa_info = resultado.get("empresa_info", {})
        if empresa_info and empresa_info.get("descripcion") != "No se encontró información":
            print()
            print("  EMPRESA:")
            print(f"  {empresa_info.get('descripcion', '')}")
            if empresa_info.get("pros"):
                print(f"  ✅ {' · '.join(empresa_info['pros'][:3])}")
            if empresa_info.get("contras"):
                print(f"  ⚠️  {' · '.join(empresa_info['contras'][:2])}")

        carta = resultado.get("carta", "")
        if carta:
            print()
            print("  CARTA DE MOTIVACIÓN:")
            sep()
            print(carta)

    # Ruta: gaps
    elif ruta == "gaps":
        analisis = resultado.get("gaps_analisis", {})
        print()
        print("  POR QUÉ NO APLICA:")
        print(f"  {analisis.get('resumen', '')}")
        if analisis.get("gaps_criticos"):
            print()
            print("  Gaps críticos:")
            for g in analisis["gaps_criticos"]:
                print(f"    • {g}")
        if analisis.get("como_cerrarlos"):
            print()
            print("  Cómo cerrarlos:")
            for item in analisis["como_cerrarlos"][:3]:
                print(f"    • {item.get('gap', '')}: {item.get('accion', '')} ({item.get('tiempo', '')})")

    # Ruta: over_qualification
    elif ruta == "over_qualification":
        analisis = resultado.get("over_analisis", {})
        print()
        print("  SOBRE-CALIFICACIÓN:")
        print(f"  {analisis.get('resumen', '')}")
        if analisis.get("riesgos"):
            print()
            print("  Riesgos de postularse:")
            for r in analisis["riesgos"]:
                print(f"    • {r}")
        excepciones = analisis.get("excepciones")
        if excepciones:
            print()
            print(f"  Cuándo podría tener sentido: {excepciones}")

    # Ruta: fuera_de_rubro
    elif ruta == "fuera_de_rubro":
        analisis = resultado.get("rubro_analisis", {})
        print()
        print("  FUERA DEL RUBRO:")
        print(f"  {analisis.get('resumen', '')}")
        print(f"  Sector oferta : {analisis.get('sector_oferta', '?')}")
        print(f"  Sector perfil : {analisis.get('sector_perfil', '?')}")
        podria = analisis.get("podria_aplicar")
        if podria:
            print(f"  ¿Podría aplicar igual? Sí — {analisis.get('razon_aplicar', '')}")
        else:
            print("  ¿Podría aplicar igual? No")

    sep()
    print()


# ── Modo HTTP (opcional) ──────────────────────────────────────────────────────

def analizar_via_http(url: str, oferta_texto: str) -> tuple[dict, float]:
    """Llama al endpoint /analyze via HTTP en lugar del grafo directo."""
    import requests
    t = time.time()
    response = requests.post(
        f"{url}/analyze",
        json={"oferta_texto": oferta_texto, "oferta_url": None},
        timeout=120,
    )
    response.raise_for_status()
    return response.json(), round(time.time() - t, 1)


def analizar_directo(oferta_texto: str) -> tuple[dict, float]:
    """Llama al grafo directamente — más rápido para desarrollo."""
    from app.agent import graph
    t = time.time()
    resultado = graph.invoke({
        "oferta_texto": oferta_texto,
        "oferta_url"  : None,
    })
    return resultado, round(time.time() - t, 1)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="CLI de testeo — job_agent")
    parser.add_argument(
        "--url",
        default=None,
        help="Si se pasa, usa HTTP en lugar del grafo directo. Ej: http://localhost:8080",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Ruta a un archivo .md o .txt con el texto de la oferta. Analiza y sale.",
    )
    args = parser.parse_args()

    header()

    if args.url:
        print(f"  Modo: HTTP → {args.url}")
    else:
        print("  Modo: grafo directo (importando app.agent)")
    print()

    # Modo archivo — analiza y sale sin loop interactivo
    if args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"  Error: archivo no encontrado: {args.file}")
            return
        oferta = path.read_text(encoding="utf-8").strip()
        if not oferta:
            print(f"  Error: el archivo está vacío.")
            return
        print(f"  Leyendo oferta desde: {args.file}")
        print()
        print("  Analizando...")
        print()
        try:
            if args.url:
                resultado, tiempo = analizar_via_http(args.url, oferta)
            else:
                resultado, tiempo = analizar_directo(oferta)
            mostrar_resultado(resultado, tiempo)
        except Exception as e:
            print(f"\n  Error: {e}\n")
        return

    while True:
        try:
            oferta = leer_oferta()
        except (KeyboardInterrupt, EOFError):
            print("\n\n  Sesión terminada.")
            break

        if not oferta:
            continue

        if oferta.lower() == "/salir":
            print("\n  Sesión terminada.")
            break

        if oferta.lower() == "/ayuda":
            ayuda()
            continue

        # Analizar
        print()
        print("  Analizando...")
        print()

        try:
            if args.url:
                resultado, tiempo = analizar_via_http(args.url, oferta)
            else:
                resultado, tiempo = analizar_directo(oferta)

            mostrar_resultado(resultado, tiempo)

        except KeyboardInterrupt:
            print("\n  Análisis cancelado.")
            print()
        except Exception as e:
            print(f"\n  Error: {e}\n")


if __name__ == "__main__":
    main()