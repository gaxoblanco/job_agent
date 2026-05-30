# app/nodes/generar_carta.py
# job_agent — genera la carta de motivación.
# temperature=0.2 para consistencia.
# Produce dos versiones:
#   carta      — texto plano (CLI, copiar/pegar)
#   carta_html — carta + firma HTML (dashboard, email)

from langchain_ollama import ChatOllama
from app.state import AgentState
from app.config import get_llm, MODEL_PROVIDER, OLLAMA_BASE_URL, OLLAMA_MODEL
from app.utils import formatear_chunks, formatear_empresa_info

# Proyectos reales del candidato — el LLM SOLO puede citar estos nombres
PROYECTOS_REALES = """
Proyectos reales del candidato (SOLO estos nombres son válidos para citar):
- "Personal RAG Chatbot" — RAG en producción con LangChain + ChromaDB + Ollama + HuggingFace API
- "WhatsApp Booking Bot" — sistema conversacional para centros de salud con Twilio + Flask + spaCy, en producción con clientes reales
- "Lineup" — plataforma que lee festival posters y genera playlists en Spotify via OCR + Python microservices + Angular
- "Neural Network Interpretability" — serie de experimentos con XGBoost/SHAP, DistilBERT/LIME, CNN activation analysis en Streamlit
- "Logistics Platform" — React web + React Native mobile con Redux, OCR de órdenes de entrega
- "Ticket Sales Platform" — PHP + autenticación, proyecto final de carrera
- "Portfolio Three.js" — Angular + SASS + Three.js
"""

SYSTEM = """Eres un redactor experto en cartas de motivación para posiciones técnicas.
Escribe una carta corta, directa y específica.

PROYECTOS VÁLIDOS PARA CITAR (solo estos, con sus nombres exactos):
{proyectos}

REGLAS ESTRICTAS:
- MÁXIMO 150 palabras — detenerte al límite
- 2 párrafos: (1) por qué aplicás + proyecto real con nombre exacto, (2) skills concretos
- Saludo: "Hola [empresa],"
- Citar proyectos SOLO por sus nombres exactos de la lista de arriba
- LangChain, ChromaDB, FastAPI son LIBRERÍAS — NO son nombres de proyectos
- Solo mencionar skills que el candidato tiene — no las de la oferta que no tiene
- Terminar con punto, sin firma

Escribe ÚNICAMENTE el cuerpo de la carta.
Idioma: {idioma}"""

USER = """PUESTO:
Rol: {rol}
Empresa: {empresa}
Stack requerido por la oferta (NO mencionar como experiencia propia si no está en el perfil): {stack_requerido}
Descripción: {descripcion}
Beneficios: {beneficios}

INFORMACIÓN DE LA EMPRESA:
{empresa_info}

PERFIL DEL CANDIDATO (usar SOLO esto para redactar — no inventar):
{chunks}

Skills del candidato que matchean con la oferta (contexto para la carta, NO listar al final):
{matches}

Score de match: {score}/100

INSTRUCCIÓN FINAL:
- Escribir usando solo proyectos y skills del perfil del candidato
- NO listar las skills al final de la carta
- La carta termina con el último párrafo, sin listas adicionales
- Máximo 150 palabras"""


# ── Firma HTML ────────────────────────────────────────────────────────────────
# Plantilla fija — se adjunta al final de carta_html.
# Los datos personales están hardcodeados — no cambian por oferta.

FIRMA_HTML = """
<hr style="border:none;border-top:1px solid var(--border);margin:20px 0 16px 0;">
<div style="font-family:var(--font-sans);">
  <p style="margin:0 0 2px 0;font-size:15px;font-weight:600;color:var(--text-primary);">Gastón Blanco</p>
  <p style="margin:0 0 12px 0;font-size:12px;color:var(--text-muted);line-height:1.4;">Fullstack Developer · ML/AI · RAG &amp; AI Agent Systems</p>
  <div style="display:flex;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
    <a href="https://gaxoblanco.com" style="display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--text-muted);text-decoration:none;background:rgba(255,255,255,0.04);border:1px solid var(--border);border-radius:5px;padding:4px 10px;">
      🌐 gaxoblanco.com
    </a>
    <a href="https://linkedin.com/in/gaxoblanco" style="display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--text-muted);text-decoration:none;background:rgba(255,255,255,0.04);border:1px solid var(--border);border-radius:5px;padding:4px 10px;">
      💼 LinkedIn
    </a>
    <a href="https://github.com/gaxoblanco" style="display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--text-muted);text-decoration:none;background:rgba(255,255,255,0.04);border:1px solid var(--border);border-radius:5px;padding:4px 10px;">
      🐙 GitHub
    </a>
  </div>
  <span style="display:inline-flex;align-items:center;gap:5px;font-size:11px;font-weight:500;color:var(--accent-green);background:rgba(110,231,183,0.1);border:1px solid rgba(110,231,183,0.25);border-radius:20px;padding:2px 9px;">
    🟢 Disponible para nuevos proyectos
  </span>
</div>"""


def _carta_a_html(carta: str) -> str:
    """
    Convierte la carta en texto plano a HTML y agrega la firma.
    Cada párrafo separado por línea vacía se convierte en <p>.
    """
    # Convertir párrafos
    parrafos = [p.strip() for p in carta.split("\n\n") if p.strip()]
    cuerpo_html = "\n".join(
        f'<p style="margin:0 0 14px 0;font-size:14px;color:var(--text-primary);line-height:1.7;">{p}</p>'
        for p in parrafos
    )
    return f"""\
<div style="font-family:var(--font-sans);max-width:600px;">
{cuerpo_html}
</div>
{FIRMA_HTML}"""


def _get_llm_carta():
    if MODEL_PROVIDER == "ollama":
        return ChatOllama(
            model       = OLLAMA_MODEL,
            base_url    = OLLAMA_BASE_URL,
            temperature = 0.2,
        )
    return get_llm()


def generar_carta(state: AgentState) -> dict:
    """
    Genera la carta y produce dos versiones:
        carta      — texto plano para CLI
        carta_html — HTML con firma para dashboard/email
    """
    oferta       = state.get("oferta", {})
    evaluacion   = state.get("evaluacion", {})
    empresa_info = state.get("empresa_info")
    chunks       = state.get("chunks_cv", [])
    idioma       = oferta.get("idioma", "es")

    try:
        llm    = _get_llm_carta()
        system = SYSTEM.format(idioma=idioma, proyectos=PROYECTOS_REALES)
        user   = USER.format(
            rol             = oferta.get("rol", ""),
            empresa         = oferta.get("empresa", ""),
            stack_requerido = ", ".join(oferta.get("stack_requerido", [])),
            descripcion     = oferta.get("descripcion", ""),
            beneficios      = ", ".join(oferta.get("beneficios", [])) or "no especificados",
            empresa_info    = formatear_empresa_info(empresa_info),
            chunks          = formatear_chunks(chunks),
            matches         = ", ".join(
                str(m) if not isinstance(m, str) else m
                for m in evaluacion.get("matches", [])
            ),
            score           = evaluacion.get("score", 0),
        )

        respuesta = llm.invoke(f"{system}\n\n{user}")
        carta     = respuesta.content if hasattr(respuesta, "content") else str(respuesta)
        carta     = carta.strip()

        print(f"[generar_carta] {len(carta.split())} palabras, idioma={idioma}")

    except Exception as e:
        return {
            "error"      : f"Error generando la carta: {e}",
            "error_nodo" : "generar_carta",
            "ruta"       : "error",
        }

    return {
        "carta"      : carta,
        "carta_html" : _carta_a_html(carta),
    }