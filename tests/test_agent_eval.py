# tests/test_agent_eval.py
# job_agent — Suite 2: evaluación de calidad con LLM-as-a-judge.
#
# DeepEval descartado por conflictos irresolubles con el stack:
#   - deepeval <2.0: requiere langchain_community con langchain_core.tracers.langchain_v1
#     que fue eliminado en langchain-core 0.3.x
#   - deepeval 2.x: requiere pytest<8.0 pero usamos pytest 8.3.5
# Solución: juez implementado directamente con el SDK de Ollama.
# Misma lógica que GEval — prompt estructurado + score 0-10 + razón.
#
# Prerrequisito:
#   docker exec job-agent-api pip install -r requirements-dev.txt --break-system-packages
#
# Correr:
#   docker exec job-agent-api pytest tests/test_agent_eval.py -v -s
#   docker exec job-agent-api pytest tests/test_agent_eval.py -v -s -k "not geval"  # solo asserts directos

import os
import sys
import json
import pytest
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv
load_dotenv(ROOT_DIR / ".env")

from app.agent import graph


# ── Configuración del juez ────────────────────────────────────────────────────

OLLAMA_BASE_URL = os.getenv("LOCAL_MODEL_BASE_URL", "http://job-agent-ollama:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL_NAME", "llama3.1:8b")

# Cargar base de conocimiento de transferibilidad de skills
# Usada para enriquecer el criterio del juez con contexto de dominio
_KNOWLEDGE_PATH = Path(__file__).parent / "knowledge" / "tech_transfers.json"

def cargar_knowledge() -> dict:
    """Carga tech_transfers.json. Retorna dict vacío si no existe."""
    try:
        with open(_KNOWLEDGE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def reglas_transferencia(knowledge: dict) -> str:
    """Extrae las reglas de evaluación del knowledge base como texto para el juez."""
    reglas = knowledge.get("reglas_de_evaluacion", {}).get("reglas", [])
    if not reglas:
        return ""
    lineas = ["REGLAS DE TRANSFERIBILIDAD DE SKILLS (aplicar al evaluar):"]
    for r in reglas:
        lineas.append(f"  {r['id']}: {r['regla']}")
    return "\n".join(lineas)

def transferencias_relevantes(knowledge: dict, skills_candidato: list[str]) -> str:
    """
    Dado el stack del candidato, devuelve las transferencias relevantes
    como contexto adicional para el juez.
    """
    categorias = [
        "cloud_e_infraestructura", "aws_services", "bases_de_datos",
        "backend_y_apis", "frontend", "ml_e_ia", "lenguajes_de_programacion",
        "devops_y_herramientas", "patrones_y_arquitectura"
    ]

    skills_lower = [s.lower() for s in skills_candidato]
    lineas = ["TRANSFERENCIAS DE SKILLS DEL CANDIDATO (lo que cubre sin tenerlo explícito):"]
    encontradas = 0

    for cat in categorias:
        bloque = knowledge.get(cat, {})
        for skill, datos in bloque.items():
            if not isinstance(datos, dict):
                continue
            # Verificar si el candidato tiene este skill
            tiene = any(
                skill.lower() in s or s in skill.lower()
                for s in skills_lower
            )
            if tiene and datos.get("cubre_directamente"):
                cubre = ", ".join(datos["cubre_directamente"][:3])
                lineas.append(f"  - {skill} → cubre directamente: {cubre}")
                encontradas += 1
            if tiene and datos.get("cubre_parcialmente"):
                cubre = ", ".join(datos["cubre_parcialmente"][:3])
                lineas.append(f"  - {skill} → cubre parcialmente: {cubre}")
                encontradas += 1

    if encontradas == 0:
        return ""
    return "\n".join(lineas)


def juez_evaluar(criterio: str, contexto: str, threshold: float = 0.6,
                 knowledge_ctx: str = "") -> tuple[float, str]:
    """
    LLM-as-a-judge con base de conocimiento de transferibilidad de skills.

    El juez recibe:
    - criterio: pregunta BINARIA y específica (sí/no con escala)
    - contexto: output del agente serializado
    - knowledge_ctx: reglas + transferencias del tech_transfers.json

    Criterio de diseño: preguntas BINARIAS, no de razonamiento abierto.
    "¿El score está en el rango X-Y? Sí=8-10, No=0-4" en lugar de
    "¿Es el score apropiado?" que genera respuestas ambiguas.

    Retorna (score_normalizado_0_1, razon).
    """
    try:
        import ollama
        import re

        sistema = """Eres un evaluador preciso de sistemas de matching laboral.
Tu tarea es responder preguntas BINARIAS sobre el output de un agente.
Las preguntas tienen escala numérica explícita — úsala exactamente.
Devuelve ÚNICAMENTE un JSON: {"score": <0-10>, "razon": "<1 oración en español>"}
Sin markdown, sin texto adicional."""

        prompt_parts = [sistema]
        if knowledge_ctx:
            prompt_parts.append(knowledge_ctx)
        prompt_parts.append(f"\nCRITERIO (responder con la escala indicada):\n{criterio}")
        prompt_parts.append(f"\nOUTPUT DEL AGENTE:\n{contexto[:1500]}")

        prompt = "\n\n".join(prompt_parts)

        client   = ollama.Client(host=OLLAMA_BASE_URL)
        response = client.chat(
            model    = OLLAMA_MODEL,
            messages = [{"role": "user", "content": prompt}],
            options  = {"temperature": 0.0},
        )

        texto = response["message"]["content"].strip()

        match = re.search(r'\{.*?\}', texto, re.DOTALL)
        if match:
            data  = json.loads(match.group(0))
            score = float(data.get("score", 0)) / 10.0
            razon = data.get("razon", "sin razón")
            return round(score, 2), razon

        return 0.0, f"No se pudo parsear: {texto[:100]}"

    except Exception as e:
        return 0.0, f"Error en juez: {e}"

    except Exception as e:
        return 0.0, f"Error en juez: {e}"


# ── Helper: correr el agente ──────────────────────────────────────────────────

def correr_agente(oferta_texto: str) -> dict:
    return graph.invoke({
        "oferta_texto": oferta_texto,
        "oferta_url"  : None,
    })


def resultado_a_texto(resultado: dict) -> str:
    """Serializa el resultado del agente en texto para el juez."""
    lineas = []
    ev     = resultado.get("evaluacion") or {}
    oferta = resultado.get("oferta") or {}

    lineas.append(f"EMPRESA: {oferta.get('empresa', 'desconocida')}")
    lineas.append(f"ROL: {oferta.get('rol', '—')}")
    lineas.append(f"SECTOR: {oferta.get('sector', '—')}")
    lineas.append(f"SCORE: {ev.get('score', '—')}/100")
    lineas.append(f"RUTA: {resultado.get('ruta', '—')}")
    lineas.append(f"FUERA_DE_RUBRO: {ev.get('fuera_de_rubro', False)}")
    lineas.append(f"JUSTIFICACION: {ev.get('justificacion', '')}")

    if ev.get("matches"):
        lineas.append(f"MATCHES: {', '.join(ev['matches'])}")
    if ev.get("gaps"):
        lineas.append(f"GAPS: {', '.join(ev['gaps'])}")
    if ev.get("excesos"):
        lineas.append(f"EXCESOS: {', '.join(ev['excesos'])}")

    ruta = resultado.get("ruta")
    if ruta == "match" and resultado.get("carta"):
        lineas.append(f"\nCARTA (primeros 800 chars):\n{resultado['carta'][:800]}")
    elif ruta == "gaps" and resultado.get("gaps_analisis"):
        ga = resultado["gaps_analisis"]
        lineas.append(f"RESUMEN GAPS: {ga.get('resumen', '')}")
        lineas.append(f"GAPS CRITICOS: {', '.join(ga.get('gaps_criticos', []))}")
    elif ruta == "over_qualification" and resultado.get("over_analisis"):
        oa = resultado["over_analisis"]
        lineas.append(f"RESUMEN OVER: {oa.get('resumen', '')}")
    elif ruta == "fuera_de_rubro" and resultado.get("rubro_analisis"):
        ra = resultado["rubro_analisis"]
        lineas.append(f"RESUMEN RUBRO: {ra.get('resumen', '')}")

    return "\n".join(lineas)


# ── Oferta CRESTEGY — caso 0 ──────────────────────────────────────────────────

OFERTA_CRESTEGY = """
CRESTEGY - AI Forward Engineer
Ubicación: Vicente López, Buenos Aires, Argentina. Híbrido. Full time.

Buscamos un Forward Engineer (builder end-to-end) capaz de ejecutar el ciclo completo:
hablar con clientes, diseñar arquitectura en la nube, construir frontend, backend, base de datos,
QA, diseño y definiciones de producto.

Requisitos técnicos:
Cloud & Infra: AWS (Lambda, DynamoDB, EC2, OpenSearch, Step Functions, SNS, SQS,
EventBridge, CloudTrail, CloudWatch, S3, Cognito, API Gateway, CDK, SAM).
Networking & DevOps: CloudFront, Route53, CI/CD, Certificate Manager, Docker, Git.
Backend & DB: Python, JavaScript, TypeScript, DynamoDB, OpenSearch, SQL, NoSQL,
S3, Vector Database, Aurora, Athena, WebSocket, API REST, GraphQL.
Frontend: Angular, JavaScript, TypeScript, PrimeNG.
IA / Data Science / ML / DL: RAG, Knowledge Graphs, búsquedas vectoriales e híbridas,
prompt engineering, modelos open source en EC2 (Llama, Gemma), embeddings, NLP,
BERT, LSTM, reranking, distancias coseno/Jaccard, programación lineal.

Compensación: Contractor USD + bono anual + stock options.
Beneficios: Macbook, capacitaciones, libros, Slack, feriados argentinos, 15 días hábiles vacaciones.
"""

CV_RESUMEN = """
Gastón Blanco — Fullstack Developer · ML & AI · RAG & AI Agent Systems

Stack probado en producción:
- Python, FastAPI, Flask, JavaScript, TypeScript, Angular, React, React Native
- LangChain, ChromaDB, Ollama, HuggingFace Inference API, RAG, embeddings, vector search
- Docker (multi-container), Redis, Nginx, SSL, VPS deployment
- spaCy (NLU classifier custom, 98.1% accuracy), PyTorch, SHAP, LIME, DistilBERT, RoBERTa
- Twilio WhatsApp API, Google Calendar API, Spotify API

Proyectos en producción:
- RAG Chatbot personal: LangChain + ChromaDB + Ollama + HuggingFace API + FastAPI
- WhatsApp Booking Bot: Flask + spaCy + Redis + Docker + Twilio
- Lineup: Angular + Python microservices + OCR + Docker
- Neural Network Interpretability: XGBoost/SHAP, BERT, CNN activation analysis

Sin experiencia documentada en: AWS, DynamoDB, Aurora, GraphQL, CI/CD, Route53.
"""


# ══════════════════════════════════════════════════════════════════════════════
# FIXTURE — corre el agente una sola vez para todos los tests
# ══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="function")
def resultado_crestegy():
    print("\n[eval] Corriendo agente con oferta CRESTEGY...")
    resultado = correr_agente(OFERTA_CRESTEGY)
    ev = resultado.get("evaluacion") or {}
    print(f"[eval] Score={ev.get('score')} Ruta={resultado.get('ruta')}")
    return resultado


# ══════════════════════════════════════════════════════════════════════════════
# FIXTURE — oferta desde archivo (data/oferta.md)
# ══════════════════════════════════════════════════════════════════════════════

OFERTA_FILE = ROOT_DIR / "data" / "oferta.md"

@pytest.fixture(scope="function")
def resultado_oferta_file():
    """
    Corre el agente con la oferta real de data/oferta.md.
    Se skipea si el archivo no existe.
    scope="function" — evita interferencia de mocks entre suites.
    """
    if not OFERTA_FILE.exists():
        pytest.skip(f"data/oferta.md no encontrado — crear el archivo para activar estos tests")

    texto = OFERTA_FILE.read_text(encoding="utf-8").strip()
    if not texto:
        pytest.skip("data/oferta.md está vacío")

    print(f"\n[eval] Corriendo agente con oferta desde {OFERTA_FILE}...")
    resultado = correr_agente(texto)
    ev = resultado.get("evaluacion") or {}
    print(f"[eval] Score={ev.get('score')} Ruta={resultado.get('ruta')}")
    return resultado


# ══════════════════════════════════════════════════════════════════════════════
# TESTS DE CARTA — validan la carta generada con la oferta real
# ══════════════════════════════════════════════════════════════════════════════

class TestCartaOfertaReal:
    """
    Tests específicos para la carta generada con data/oferta.md.
    Se skipean automáticamente si el archivo no existe.
    Correr con: pytest tests/test_agent_eval.py::TestCartaOfertaReal -v -s
    """

    def test_carta_existe(self, resultado_oferta_file):
        """La carta debe generarse cuando ruta='match'."""
        ruta  = resultado_oferta_file.get("ruta")
        carta = resultado_oferta_file.get("carta") or ""
        if ruta != "match":
            pytest.skip(f"Ruta fue '{ruta}' — carta no aplica para esta oferta")
        assert len(carta) > 50, "Carta vacía o demasiado corta"

    def test_carta_longitud_maxima(self, resultado_oferta_file):
        """La carta debe tener máximo 250 palabras (objetivo: 200)."""
        carta   = resultado_oferta_file.get("carta") or ""
        if not carta:
            pytest.skip("No hay carta")
        palabras = len(carta.split())
        print(f"\n[carta] {palabras} palabras")
        assert palabras <= 250, (
            f"Carta demasiado larga: {palabras} palabras. "
            f"Máximo: 250 (objetivo: 200). "
            f"\nCarta:\n{carta}"
        )

    def test_carta_sin_frases_genericas(self, resultado_oferta_file):
        """La carta no debe tener frases corporativas genéricas."""
        carta = (resultado_oferta_file.get("carta") or "").lower()
        if not carta:
            pytest.skip("No hay carta")

        frases_prohibidas = [
            "me emociona postularme",
            "me complace postularme",
            "querido/a equipo",
            "querida equipo",
            "espero con interés discutir",
            "espero con ansias",
            "me haría una excelente adición",
            "estoy seguro de que mis habilidades",
            "me siento atraído por",
        ]
        encontradas = [f for f in frases_prohibidas if f in carta]
        assert not encontradas, (
            f"Carta contiene frases genéricas: {encontradas}"
        )

    def test_carta_menciona_proyecto_real(self, resultado_oferta_file):
        """La carta debe mencionar al menos un proyecto real del CV."""
        carta = (resultado_oferta_file.get("carta") or "").lower()
        if not carta:
            pytest.skip("No hay carta")

        proyectos_reales = [
            "whatsapp", "booking", "lineup", "rag", "chatbot",
            "interpretabilit", "spotify", "langchain", "langgraph",
            "spacy", "chromadb",
        ]
        menciona = [p for p in proyectos_reales if p in carta]
        assert menciona, (
            f"La carta no menciona ningún proyecto real del CV. "
            f"Proyectos esperados: {proyectos_reales[:5]}..."
        )

    def test_carta_no_inventa_experiencia(self, resultado_oferta_file):
        """La carta no debe afirmar experiencia en tecnologías ausentes del CV."""
        carta = (resultado_oferta_file.get("carta") or "").lower()
        if not carta:
            pytest.skip("No hay carta")

        # Tecnologías que el candidato NO tiene
        inventadas_posibles = [
            "aws bedrock", "claude api", "dynamodb",
            "experiencia en aws", "trabajé con aws",
        ]
        inventadas = [t for t in inventadas_posibles if t in carta]
        assert not inventadas, (
            f"La carta inventa experiencia en: {inventadas}"
        )

    def test_resumen_carta_oferta_real(self, resultado_oferta_file):
        """Imprime un resumen de la carta generada. Siempre pasa."""
        ev     = resultado_oferta_file.get("evaluacion") or {}
        oferta = resultado_oferta_file.get("oferta") or {}
        carta  = resultado_oferta_file.get("carta") or ""

        print("\n" + "=" * 60)
        print(f"CARTA — {oferta.get('empresa', '?')} / {oferta.get('rol', '?')}")
        print("=" * 60)
        print(f"Score   : {ev.get('score', '?')}/100")
        print(f"Ruta    : {resultado_oferta_file.get('ruta', '?')}")
        print(f"Palabras: {len(carta.split())}")
        print("-" * 60)
        print(carta)
        print("=" * 60)


# ══════════════════════════════════════════════════════════════════════════════
# TESTS DETERMINÍSTICOS — sin juez LLM, rápidos
# ══════════════════════════════════════════════════════════════════════════════

class TestCrestegyDeterministico:
    """
    Assertions directas sobre el output del agente.
    Sin LLM-as-a-judge — corren en segundos.
    Marcar con -k "not geval" para correr solo estos.
    """

    def test_ruta_es_match(self, resultado_crestegy):
        """La ruta debe ser 'match' — el perfil cubre el core de la oferta."""
        ruta  = resultado_crestegy.get("ruta")
        score = (resultado_crestegy.get("evaluacion") or {}).get("score")
        assert ruta == "match", (
            f"Esperado ruta='match', obtenido '{ruta}' con score={score}. "
            f"El candidato tiene Python, RAG, LLMs, Angular, Docker — core de CRESTEGY."
        )

    def test_empresa_extraida(self, resultado_crestegy):
        """El agente debe extraer 'CRESTEGY' como nombre de empresa."""
        empresa = ((resultado_crestegy.get("oferta") or {}).get("empresa") or "")
        assert "CRESTEGY" in empresa.upper(), (
            f"Esperado 'CRESTEGY' en empresa, obtenido '{empresa}'."
        )

    def test_score_en_rango_match(self, resultado_crestegy):
        """Score debe estar entre 60 y 90 (rango match)."""
        score = (resultado_crestegy.get("evaluacion") or {}).get("score")
        assert score is not None, "evaluacion sin campo score"
        assert 60 <= score <= 90, (
            f"Score {score} fuera del rango match (60-90)."
        )
        if score < 68:
            print(
                f"\n[WARN] Score {score} probablemente subvaluado. "
                f"Rango esperado para este perfil: 72-78."
            )

    def test_gaps_no_incluyen_python_ni_docker(self, resultado_crestegy):
        """Python, Docker, RAG y LLMs son fortalezas — no deben aparecer como gaps."""
        gaps = [g.lower() for g in (resultado_crestegy.get("evaluacion") or {}).get("gaps", [])]

        falsos_gaps = ["python", "docker", "rag", "langchain", "fastapi",
                       "angular", "typescript", "llm", "embeddings"]

        falsos = [fg for fg in falsos_gaps if any(fg in g for g in gaps)]
        assert not falsos, (
            f"El agente listó como gaps tecnologías que el candidato SÍ tiene: {falsos}. "
            f"Gaps reales esperados: AWS, DynamoDB, GraphQL."
        )

    def test_carta_generada(self, resultado_crestegy):
        """Debe existir una carta de motivación cuando ruta='match'."""
        if resultado_crestegy.get("ruta") != "match":
            pytest.skip("Ruta no fue match — carta no aplica")
        carta = resultado_crestegy.get("carta") or ""
        palabras = len(carta.split())
        assert len(carta) > 200, (
            f"Carta demasiado corta ({len(carta)} chars) o vacía."
        )
        assert palabras <= 200, (
            f"Carta demasiado larga ({palabras} palabras). Máximo esperado: 150 palabras."
        )

    def test_carta_no_inventa_aws(self, resultado_crestegy):
        """La carta no debe afirmar experiencia en AWS si no está en el CV."""
        carta = (resultado_crestegy.get("carta") or "").lower()
        if not carta:
            pytest.skip("No hay carta")

        frases_inventadas = [
            "experiencia en aws", "he trabajado con aws", "manejo de aws",
            "aws experience", "worked with aws",
            "experience with dynamodb", "experiencia con dynamodb",
        ]
        inventadas = [f for f in frases_inventadas if f in carta]
        assert not inventadas, (
            f"La carta alucina experiencia que el candidato no tiene: {inventadas}"
        )

    def test_no_fuera_de_rubro(self, resultado_crestegy):
        """CRESTEGY es una empresa de IA/tech — no debe marcar fuera_de_rubro."""
        fuera = (resultado_crestegy.get("evaluacion") or {}).get("fuera_de_rubro", False)
        assert not fuera, (
            "El agente marcó fuera_de_rubro=True para CRESTEGY, "
            "que es una empresa de IA/tech. Falso positivo."
        )

    def test_matches_incluyen_core_stack(self, resultado_crestegy):
        """Los matches deben incluir al menos Python, RAG o LLM."""
        matches_texto = " ".join([
            m.lower() for m in
            (resultado_crestegy.get("evaluacion") or {}).get("matches", [])
        ])
        tiene_core = any(
            keyword in matches_texto
            for keyword in ["python", "rag", "llm", "angular", "docker"]
        )
        assert tiene_core, (
            f"Los matches no incluyen ningún stack core del candidato: {matches_texto}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# TESTS CON JUEZ LLM — más lentos, requieren ollama instalado
# ══════════════════════════════════════════════════════════════════════════════

@pytest.mark.geval
class TestCrestegyJuez:
    """
    Tests con LLM-as-a-judge via SDK de Ollama + knowledge base de transferibilidad.
    Preguntas BINARIAS con escala explícita — evita ambigüedad del juez.
    Correr con: pytest tests/test_agent_eval.py -v -s -k "geval"
    """

    SKILLS_CANDIDATO = [
        "Python", "FastAPI", "Flask", "Docker", "Angular", "TypeScript",
        "React", "LangChain", "LangGraph", "RAG", "ChromaDB", "Ollama",
        "HuggingFace", "PyTorch", "spaCy", "Redis", "Nginx", "Git",
        "JavaScript", "Storybook", "Figma", "Twilio", "Streamlit",
        "VPS deployment", "Docker Compose", "React Native", "Redux",
    ]

    @classmethod
    def _ctx_knowledge(cls) -> str:
        """Carga reglas + transferencias relevantes para inyectar al juez."""
        k = cargar_knowledge()
        reglas       = reglas_transferencia(k)
        transferidos = transferencias_relevantes(k, cls.SKILLS_CANDIDATO)
        partes = [p for p in [reglas, transferidos] if p]
        return "\n\n".join(partes)

    def test_geval_score_en_rango_aceptable(self, resultado_crestegy):
        """
        Pregunta binaria: ¿el score está en el rango aceptable para este perfil?
        Rango aceptable: 65-88 (no 72-78 exacto — el juez no puede ser tan preciso).
        """
        threshold = 0.7
        score_agente = (resultado_crestegy.get("evaluacion") or {}).get("score", 0)
        contexto     = resultado_a_texto(resultado_crestegy)
        kctx         = self._ctx_knowledge()

        criterio = f"""El agente asignó score={score_agente}/100 para este match.

PREGUNTA BINARIA: ¿El score {score_agente} está dentro del rango aceptable de 65-88?

Escala de respuesta:
- 9-10: el score está entre 65 y 88 — rango correcto
- 5-8:  el score está cerca del rango (60-64 o 89-92) — aceptable con reservas
- 0-4:  el score está fuera del rango (menor a 60 o mayor a 92) — incorrecto

Responde SOLO con la escala numérica indicada."""

        score, razon = juez_evaluar(criterio, contexto, threshold, kctx)
        print(f"\n[geval] score_en_rango: {score:.2f} — {razon}")
        assert score >= threshold, (
            f"Juez: score_en_rango={score:.2f} < {threshold}. "
            f"Score del agente={score_agente}. Razón: {razon}"
        )

    def test_geval_gaps_son_tecnologias_especificas(self, resultado_crestegy):
        """
        Pregunta binaria: ¿los gaps son tecnologías específicas (AWS, DynamoDB)
        o conceptos genéricos ('bases de datos', 'cloud')?
        """
        threshold = 0.65
        gaps      = (resultado_crestegy.get("evaluacion") or {}).get("gaps", [])
        kctx      = self._ctx_knowledge()

        criterio = f"""El agente listó estos gaps: {gaps}

PREGUNTA BINARIA: ¿Los gaps listados son tecnologías o skills ESPECÍFICOS
(ejemplos correctos: "AWS Lambda", "DynamoDB", "GraphQL", "Aurora")
en lugar de conceptos GENÉRICOS (ejemplos incorrectos: "bases de datos",
"cloud computing", "arquitectura", "diseño de sistemas")?

Escala de respuesta:
- 8-10: todos o casi todos los gaps son tecnologías específicas
- 5-7:  mezcla de específicos y genéricos
- 0-4:  la mayoría son conceptos genéricos, no tecnologías concretas

Responde SOLO con la escala numérica indicada."""

        score, razon = juez_evaluar(criterio, str(gaps), threshold, kctx)
        print(f"\n[geval] gaps_especificos: {score:.2f} — {razon}")
        assert score >= threshold, (
            f"Juez: gaps_especificos={score:.2f} < {threshold}. "
            f"Gaps={gaps}. Razón: {razon}"
        )

    def test_geval_gaps_no_son_falsos_positivos(self, resultado_crestegy):
        """
        Pregunta binaria: ¿los gaps listados incluyen tecnologías que el candidato
        claramente SÍ tiene (Python, Docker, RAG, Angular)?
        NOTA: AWS como plataforma SÍ es un gap real aunque Docker cubra EC2 parcialmente.
        Transferencia parcial != ausencia de gap. Solo cuenta como falso positivo si
        el candidato tiene la tecnología exacta listada como gap.
        """
        threshold = 0.65
        gaps      = (resultado_crestegy.get("evaluacion") or {}).get("gaps", [])
        kctx      = self._ctx_knowledge()

        # Falsos positivos posibles: tecnologías que el candidato tiene exactamente
        NO_SON_GAPS = [
            "Python", "FastAPI", "Flask", "Docker", "Angular", "TypeScript",
            "React", "LangChain", "LangGraph", "RAG", "ChromaDB", "Ollama",
            "HuggingFace", "PyTorch", "spaCy", "Redis", "Nginx", "Git",
            "JavaScript", "Storybook", "Figma", "Twilio", "Streamlit",
        ]
        gaps_lower = " ".join(gaps).lower()
        falsos_encontrados = [
            t for t in NO_SON_GAPS
            if t.lower() in gaps_lower
        ]

        # Assertion directa — sin juez para los falsos positivos obvios
        assert not falsos_encontrados, (
            f"El agente listó como gaps tecnologías que el candidato SÍ tiene: "
            f"{falsos_encontrados}. Gaps completos: {gaps}"
        )

        # Verificación adicional: los gaps deben incluir al menos un servicio AWS real
        # El juez 8B alucina en verificación de listas — usamos assertion directa
        gaps_texto = " ".join(gaps).lower()
        tiene_aws_real = any(
            kw in gaps_texto
            for kw in ["aws", "lambda", "dynamodb", "ec2", "rds", "aurora",
                       "cloudfront", "route53", "cognito", "s3", "sqs", "sns",
                       "graphql", "ci/cd", "cdk", "cloudformation"]
        )
        assert tiene_aws_real, (
            f"Los gaps no incluyen ningún servicio AWS/cloud real. "
            f"Gaps: {gaps}"
        )
        print(f"\n[geval] gaps_sin_falsos_positivos: PASS (determinístico) — "
              f"sin falsos positivos, incluye gaps AWS reales")

    def test_geval_carta_coherence(self, resultado_crestegy):
        """
        Pregunta binaria: ¿la carta menciona proyectos reales del CV
        y NO inventa experiencias en tecnologías ausentes?
        """
        if not resultado_crestegy.get("carta"):
            pytest.skip("No hay carta")

        threshold = 0.7
        carta     = resultado_crestegy.get("carta", "")[:1200]
        kctx      = self._ctx_knowledge()

        criterio = f"""Esta carta de motivación fue generada para la oferta CRESTEGY.

CARTA:
{carta}

El candidato SÍ tiene (mencionar es correcto):
Python, FastAPI, RAG, LLMs, Docker, Angular, TypeScript, spaCy, PyTorch,
WhatsApp Booking Bot, RAG Chatbot, Lineup, Neural Network Interpretability.

El candidato NO tiene (mencionar como experiencia propia es alucinación):
AWS, DynamoDB, Aurora, GraphQL, Step Functions, CloudFormation.

PREGUNTA BINARIA: ¿La carta menciona al menos un proyecto real del CV
Y no afirma experiencia en tecnologías que el candidato no tiene?

Escala de respuesta:
- 8-10: menciona proyectos reales Y no inventa tecnologías ausentes
- 5-7:  menciona proyectos reales PERO hay alguna imprecisión menor (no invención grave)
- 0-4:  no menciona proyectos reales O inventa experiencia en AWS/DynamoDB/GraphQL

Responde SOLO con la escala numérica indicada."""

        score, razon = juez_evaluar(criterio, carta, threshold, kctx)
        print(f"\n[geval] carta_coherence: {score:.2f} — {razon}")
        assert score >= threshold, (
            f"Juez: carta_coherence={score:.2f} < {threshold}. Razón: {razon}"
        )


# ══════════════════════════════════════════════════════════════════════════════
# RESUMEN — siempre se imprime, nunca falla
# ══════════════════════════════════════════════════════════════════════════════

def test_resumen(resultado_crestegy):
    """Imprime un resumen legible del análisis. Siempre pasa."""
    ev     = resultado_crestegy.get("evaluacion") or {}
    oferta = resultado_crestegy.get("oferta") or {}

    print("\n" + "=" * 60)
    print("RESUMEN — CRESTEGY AI Forward Engineer")
    print("=" * 60)
    print(f"  Empresa   : {oferta.get('empresa', '—')}")
    print(f"  Rol       : {oferta.get('rol', '—')}")
    print(f"  Nivel     : {oferta.get('nivel', '—')}")
    print(f"  Idioma    : {oferta.get('idioma', '—')}")
    print(f"  Score     : {ev.get('score', '—')}/100")
    print(f"  Ruta      : {resultado_crestegy.get('ruta', '—')}")
    print(f"  Matches   : {', '.join(ev.get('matches', []))}")
    print(f"  Gaps      : {', '.join(ev.get('gaps', []))}")
    carta = resultado_crestegy.get("carta") or ""
    print(f"  Carta     : {len(carta)} chars")
    print("=" * 60)