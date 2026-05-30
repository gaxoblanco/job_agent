# tests/test_nodes.py
# job_agent — Suite 1: tests unitarios de nodos.
# Sin LLM real — los nodos que usan LLM se testean con mocks.
# El nodo decidir se testea directo (sin LLM — lógica pura).
#
# Correr:
#   pytest tests/test_nodes.py -v
#   pytest tests/test_nodes.py -v --tb=short

import pytest
from unittest.mock import MagicMock, patch


# ══════════════════════════════════════════════════════════════════════════════
# decidir — lógica de umbrales pura, sin LLM
# ══════════════════════════════════════════════════════════════════════════════

class TestDecidir:
    """
    decidir() es determinístico — se testea sin mocks.
    Es el nodo más crítico: bifurca todo el comportamiento del agente.
    """

    def test_score_en_rango_retorna_match(self):
        from app.nodes.decidir import decidir
        r = decidir({"evaluacion": {"score": 75, "fuera_de_rubro": False}})
        assert r["ruta"] == "match"

    def test_score_en_limite_inferior_retorna_match(self):
        """El límite inferior (MIN_SCORE) es inclusivo."""
        from app.nodes.decidir import decidir, MIN_SCORE
        r = decidir({"evaluacion": {"score": MIN_SCORE, "fuera_de_rubro": False}})
        assert r["ruta"] == "match"

    def test_score_en_limite_superior_retorna_match(self):
        """El límite superior (MAX_SCORE) es inclusivo."""
        from app.nodes.decidir import decidir, MAX_SCORE
        r = decidir({"evaluacion": {"score": MAX_SCORE, "fuera_de_rubro": False}})
        assert r["ruta"] == "match"

    def test_score_bajo_retorna_gaps(self):
        from app.nodes.decidir import decidir, MIN_SCORE
        r = decidir({"evaluacion": {"score": MIN_SCORE - 1, "fuera_de_rubro": False}})
        assert r["ruta"] == "gaps"

    def test_score_cero_retorna_gaps(self):
        from app.nodes.decidir import decidir
        r = decidir({"evaluacion": {"score": 0, "fuera_de_rubro": False}})
        assert r["ruta"] == "gaps"

    def test_score_alto_retorna_over_qualification(self):
        from app.nodes.decidir import decidir, MAX_SCORE
        r = decidir({"evaluacion": {"score": MAX_SCORE + 1, "fuera_de_rubro": False}})
        assert r["ruta"] == "over_qualification"

    def test_score_100_retorna_over_qualification(self):
        from app.nodes.decidir import decidir
        r = decidir({"evaluacion": {"score": 100, "fuera_de_rubro": False}})
        assert r["ruta"] == "over_qualification"

    def test_fuera_de_rubro_tiene_prioridad_sobre_score_valido(self):
        """fuera_de_rubro=True debe ganar aunque el score esté en rango."""
        from app.nodes.decidir import decidir
        r = decidir({"evaluacion": {"score": 75, "fuera_de_rubro": True}})
        assert r["ruta"] == "fuera_de_rubro"

    def test_fuera_de_rubro_tiene_prioridad_sobre_score_bajo(self):
        """fuera_de_rubro=True debe ganar aunque el score sea bajo."""
        from app.nodes.decidir import decidir
        r = decidir({"evaluacion": {"score": 20, "fuera_de_rubro": True}})
        assert r["ruta"] == "fuera_de_rubro"

    def test_fuera_de_rubro_false_no_interfiere(self):
        """fuera_de_rubro=False no debe alterar la decisión por score."""
        from app.nodes.decidir import decidir
        r = decidir({"evaluacion": {"score": 45, "fuera_de_rubro": False}})
        assert r["ruta"] == "gaps"

    def test_evaluacion_ausente_retorna_error(self):
        from app.nodes.decidir import decidir
        r = decidir({})
        assert r["ruta"] == "error"
        assert "error" in r
        assert r.get("error_nodo") == "decidir"

    def test_evaluacion_sin_score_retorna_error(self):
        from app.nodes.decidir import decidir
        r = decidir({"evaluacion": {"fuera_de_rubro": False}})
        assert r["ruta"] == "error"

    def test_evaluacion_none_retorna_error(self):
        from app.nodes.decidir import decidir
        r = decidir({"evaluacion": None})
        assert r["ruta"] == "error"

    def test_retorna_dict(self):
        """El nodo siempre retorna un dict — nunca None."""
        from app.nodes.decidir import decidir
        r = decidir({"evaluacion": {"score": 70, "fuera_de_rubro": False}})
        assert isinstance(r, dict)


# ══════════════════════════════════════════════════════════════════════════════
# parsear_json_llm — helper crítico usado por todos los nodos con LLM
# ══════════════════════════════════════════════════════════════════════════════

class TestParsearJsonLlm:
    """
    Sin mocks — es una función pura de string → dict.
    Testear los 4 casos de formato sucio del LLM.
    """

    def test_caso_1_json_limpio(self):
        from app.utils import parsear_json_llm
        r = parsear_json_llm('{"score": 75, "ruta": "match"}')
        assert r["score"] == 75

    def test_caso_2_markdown_con_json(self):
        from app.utils import parsear_json_llm
        r = parsear_json_llm('```json\n{"score": 75}\n```')
        assert r["score"] == 75

    def test_caso_2_markdown_sin_lang(self):
        from app.utils import parsear_json_llm
        r = parsear_json_llm('```\n{"score": 75}\n```')
        assert r["score"] == 75

    def test_caso_3_texto_antes_del_json(self):
        from app.utils import parsear_json_llm
        r = parsear_json_llm('Aquí el resultado: {"score": 75} fin')
        assert r["score"] == 75

    def test_caso_3_texto_multilinea(self):
        from app.utils import parsear_json_llm
        texto = 'Claro, aquí está mi análisis:\n{"score": 80, "fuera_de_rubro": false}'
        r = parsear_json_llm(texto)
        assert r["score"] == 80

    def test_caso_4_sin_json_lanza_valueerror(self):
        from app.utils import parsear_json_llm
        with pytest.raises(ValueError):
            parsear_json_llm("esto no tiene JSON válido")

    def test_json_con_lista(self):
        from app.utils import parsear_json_llm
        r = parsear_json_llm('{"gaps": ["Python", "Docker"], "score": 40}')
        assert r["gaps"] == ["Python", "Docker"]

    def test_json_con_bool(self):
        from app.utils import parsear_json_llm
        r = parsear_json_llm('{"fuera_de_rubro": true}')
        assert r["fuera_de_rubro"] is True


# ══════════════════════════════════════════════════════════════════════════════
# formatear_chunks — helper de contexto para prompts
# ══════════════════════════════════════════════════════════════════════════════

class TestFormatearChunks:

    def test_chunks_vacios_retorna_placeholder(self):
        from app.utils import formatear_chunks
        r = formatear_chunks([])
        assert "(sin contexto" in r.lower() or "sin contexto" in r.lower()

    def test_chunks_none_retorna_placeholder(self):
        from app.utils import formatear_chunks
        r = formatear_chunks(None)
        assert r  # no vacío

    def test_formato_con_metadata(self):
        from app.utils import formatear_chunks
        chunks = [{"texto": "Trabajé con Python 5 años.", "metadata": {"tipo": "cv", "fuente": "cv_2024"}}]
        r = formatear_chunks(chunks)
        assert "CV" in r.upper()
        assert "cv_2024" in r
        assert "Python" in r

    def test_multiples_chunks_separados(self):
        from app.utils import formatear_chunks
        chunks = [
            {"texto": "Texto A", "metadata": {"tipo": "cv",     "fuente": "cv_2024"}},
            {"texto": "Texto B", "metadata": {"tipo": "github", "fuente": "mi_repo"}},
        ]
        r = formatear_chunks(chunks)
        assert "Texto A" in r
        assert "Texto B" in r
        assert "---" in r  # separador entre chunks

    def test_chunk_sin_texto_se_omite(self):
        from app.utils import formatear_chunks
        chunks = [
            {"texto": "",           "metadata": {"tipo": "cv", "fuente": "cv_2024"}},
            {"texto": "Texto real", "metadata": {"tipo": "cv", "fuente": "cv_2024"}},
        ]
        r = formatear_chunks(chunks)
        assert "Texto real" in r


# ══════════════════════════════════════════════════════════════════════════════
# parse_oferta — con LLM mockeado
# ══════════════════════════════════════════════════════════════════════════════

# Respuesta JSON válida que el LLM "devuelve" en los mocks
_OFERTA_JSON_ES = '''{
  "rol": "Senior Python Developer",
  "empresa": "TechCorp",
  "sector": "tech",
  "nivel": "senior",
  "idioma": "es",
  "stack_requerido": ["Python", "FastAPI", "Docker"],
  "stack_deseable": ["Kubernetes"],
  "requisitos": ["5 años Python", "APIs REST"],
  "nice_to_have": [],
  "beneficios": ["remoto", "equity"],
  "modalidad": "remoto",
  "descripcion": "Desarrollador Python senior para equipo de pagos."
}'''

_OFERTA_JSON_EN = '''{
  "rol": "ML Engineer",
  "empresa": "AIStartup",
  "sector": "tech",
  "nivel": "senior",
  "idioma": "en",
  "stack_requerido": ["Python", "PyTorch"],
  "stack_deseable": [],
  "requisitos": ["3 years ML", "production experience"],
  "nice_to_have": [],
  "beneficios": [],
  "modalidad": "remoto",
  "descripcion": "ML Engineer for NLP products."
}'''


def _mock_llm(respuesta_json: str):
    """Retorna un mock de LLM que devuelve el JSON dado."""
    llm = MagicMock()
    msg = MagicMock()
    msg.content = respuesta_json
    llm.invoke.return_value = msg
    return llm


class TestParseOferta:

    def test_parsea_oferta_en_espanol(self):
        with patch("app.nodes.parse_oferta.get_llm", return_value=_mock_llm(_OFERTA_JSON_ES)):
            from app.nodes.parse_oferta import parse_oferta
            r = parse_oferta({"oferta_texto": "Senior Python Developer en TechCorp con experiencia en Python FastAPI y Docker para equipo de pagos.", "oferta_url": None})
        assert "oferta" in r
        assert r["oferta"]["idioma"] == "es"
        assert r["oferta"]["rol"] == "Senior Python Developer"

    def test_parsea_oferta_en_ingles(self):
        with patch("app.nodes.parse_oferta.get_llm", return_value=_mock_llm(_OFERTA_JSON_EN)):
            from app.nodes.parse_oferta import parse_oferta
            r = parse_oferta({"oferta_texto": "ML Engineer at AIStartup with experience in Python PyTorch and NLP for production systems.", "oferta_url": None})
        assert r["oferta"]["idioma"] == "en"

    def test_idioma_invalido_defaultea_a_es(self):
        json_idioma_raro = _OFERTA_JSON_ES.replace('"idioma": "es"', '"idioma": "zz"')
        with patch("app.nodes.parse_oferta.get_llm", return_value=_mock_llm(json_idioma_raro)):
            from app.nodes.parse_oferta import parse_oferta
            r = parse_oferta({"oferta_texto": "Senior Python Developer con experiencia en Python FastAPI Docker y sistemas distribuidos.", "oferta_url": None})
        assert r["oferta"]["idioma"] == "es"

    def test_texto_muy_corto_retorna_error(self):
        from app.nodes.parse_oferta import parse_oferta
        r = parse_oferta({"oferta_texto": "corto", "oferta_url": None})
        assert r.get("ruta") == "error"
        assert r.get("error_nodo") == "parse_oferta"

    def test_texto_vacio_retorna_error(self):
        from app.nodes.parse_oferta import parse_oferta
        r = parse_oferta({"oferta_texto": "", "oferta_url": None})
        assert r.get("ruta") == "error"

    def test_stack_requerido_es_lista(self):
        """Aunque el LLM devuelva string en lugar de lista, debe normalizarse."""
        json_stack_string = _OFERTA_JSON_ES.replace(
            '"stack_requerido": ["Python", "FastAPI", "Docker"]',
            '"stack_requerido": "Python, FastAPI"'
        )
        with patch("app.nodes.parse_oferta.get_llm", return_value=_mock_llm(json_stack_string)):
            from app.nodes.parse_oferta import parse_oferta
            r = parse_oferta({"oferta_texto": "Senior Python Developer en TechCorp con experiencia en Python FastAPI y Docker para equipo de pagos.", "oferta_url": None})
        assert isinstance(r["oferta"]["stack_requerido"], list)

    def test_fetch_url_falla_usa_fallback(self):
        """Si el fetch de URL falla, debe usar oferta_texto sin levantar error."""
        with patch("app.nodes.parse_oferta._fetch_url", return_value=None), \
             patch("app.nodes.parse_oferta.get_llm", return_value=_mock_llm(_OFERTA_JSON_ES)):
            from app.nodes.parse_oferta import parse_oferta
            r = parse_oferta({
                "oferta_texto": "Senior Python Developer en TechCorp con 5 años de experiencia requerida en Python FastAPI Docker y PostgreSQL.",
                "oferta_url"  : "https://ejemplo.com/oferta",
            })
        assert "oferta" in r
        assert r.get("ruta") != "error"

    def test_llm_falla_retorna_error(self):
        llm_que_falla = MagicMock()
        llm_que_falla.invoke.side_effect = Exception("LLM timeout")
        with patch("app.nodes.parse_oferta.get_llm", return_value=llm_que_falla):
            from app.nodes.parse_oferta import parse_oferta
            r = parse_oferta({"oferta_texto": "Senior Python Developer con 5 años de experiencia en Python FastAPI Docker y sistemas distribuidos en producción.", "oferta_url": None})
        assert r.get("ruta") == "error"
        assert "error" in r


# ══════════════════════════════════════════════════════════════════════════════
# evaluar_match — con LLM y ChromaDB mockeados
# ══════════════════════════════════════════════════════════════════════════════

_EVALUACION_JSON_MATCH = '''{
  "score": 78,
  "fuera_de_rubro": false,
  "razon_fuera_de_rubro": null,
  "justificacion": "El perfil cubre bien Python y FastAPI.",
  "matches": ["Python 5 años", "FastAPI", "Docker"],
  "gaps": ["Kubernetes"],
  "excesos": []
}'''

_EVALUACION_JSON_FUERA = '''{
  "score": 20,
  "fuera_de_rubro": true,
  "razon_fuera_de_rubro": "La empresa opera en logística, sin aplicación de ML.",
  "justificacion": "El perfil es tech pero la empresa no.",
  "matches": [],
  "gaps": [],
  "excesos": []
}'''

_CHUNKS_MOCK = [
    {"texto": "Experiencia en Python 5 años.", "metadata": {"tipo": "cv", "fuente": "cv_2024"}},
    {"texto": "FastAPI y Docker en producción.", "metadata": {"tipo": "cv", "fuente": "cv_2024"}},
]

_OFERTA_MOCK = {
    "rol"            : "Senior Python Developer",
    "empresa"        : "TechCorp",
    "sector"         : "tech",
    "nivel"          : "senior",
    "idioma"         : "es",
    "stack_requerido": ["Python", "FastAPI"],
    "stack_deseable" : ["Kubernetes"],
    "requisitos"     : ["5 años Python"],
    "descripcion"    : "Backend developer.",
}


class TestEvaluarMatch:

    def test_retorna_score_y_evaluacion(self):
        with patch("app.nodes.evaluar_match.recuperar_chunks", side_effect=lambda q: _CHUNKS_MOCK), \
             patch("app.nodes.evaluar_match._get_llm_evaluacion", return_value=_mock_llm(_EVALUACION_JSON_MATCH)):
            from app.nodes.evaluar_match import evaluar_match
            r = evaluar_match({"oferta": _OFERTA_MOCK})
        assert r["evaluacion"]["score"] == 78
        assert r["evaluacion"]["fuera_de_rubro"] is False
        assert len(r["chunks_cv"]) == 2

    def test_score_es_int(self):
        """El score debe ser int — aunque el LLM lo devuelva como float."""
        json_float = _EVALUACION_JSON_MATCH.replace('"score": 78', '"score": 78.5')
        with patch("app.nodes.evaluar_match.recuperar_chunks", side_effect=lambda q: _CHUNKS_MOCK), \
             patch("app.nodes.evaluar_match._get_llm_evaluacion", return_value=_mock_llm(json_float)):
            from app.nodes.evaluar_match import evaluar_match
            r = evaluar_match({"oferta": _OFERTA_MOCK})
        assert isinstance(r["evaluacion"]["score"], int)

    def test_fuera_de_rubro_se_propaga(self):
        with patch("app.nodes.evaluar_match.recuperar_chunks", side_effect=lambda q: _CHUNKS_MOCK), \
             patch("app.nodes.evaluar_match._get_llm_evaluacion", return_value=_mock_llm(_EVALUACION_JSON_FUERA)):
            from app.nodes.evaluar_match import evaluar_match
            r = evaluar_match({"oferta": _OFERTA_MOCK})
        assert r["evaluacion"]["fuera_de_rubro"] is True
        assert r["evaluacion"]["razon_fuera_de_rubro"] is not None

    def test_oferta_ausente_retorna_error(self):
        from app.nodes.evaluar_match import evaluar_match
        r = evaluar_match({})
        assert r.get("ruta") == "error"
        assert r.get("error_nodo") == "evaluar_match"

    def test_chroma_sin_chunks_retorna_error(self):
        with patch("app.nodes.evaluar_match.recuperar_chunks", side_effect=lambda q: []):
            from app.nodes.evaluar_match import evaluar_match
            r = evaluar_match({"oferta": _OFERTA_MOCK})
        assert r.get("ruta") == "error"

    def test_chroma_falla_retorna_error(self):
        with patch("app.nodes.evaluar_match.recuperar_chunks", side_effect=Exception("ChromaDB down")):
            from app.nodes.evaluar_match import evaluar_match
            r = evaluar_match({"oferta": _OFERTA_MOCK})
        assert r.get("ruta") == "error"

    def test_llm_sin_score_numerico_retorna_error(self):
        json_score_malo = _EVALUACION_JSON_MATCH.replace('"score": 78', '"score": "alto"')
        with patch("app.nodes.evaluar_match.recuperar_chunks", side_effect=lambda q: _CHUNKS_MOCK), \
             patch("app.nodes.evaluar_match._get_llm_evaluacion", return_value=_mock_llm(json_score_malo)):
            from app.nodes.evaluar_match import evaluar_match
            r = evaluar_match({"oferta": _OFERTA_MOCK})
        assert r.get("ruta") == "error"

    def test_listas_normalizadas_si_llm_devuelve_none(self):
        """Si el LLM omite campos de lista, deben normalizarse a []."""
        json_sin_listas = '''{
          "score": 70, "fuera_de_rubro": false,
          "razon_fuera_de_rubro": null, "justificacion": "ok"
        }'''
        with patch("app.nodes.evaluar_match.recuperar_chunks", side_effect=lambda q: _CHUNKS_MOCK), \
             patch("app.nodes.evaluar_match._get_llm_evaluacion", return_value=_mock_llm(json_sin_listas)):
            from app.nodes.evaluar_match import evaluar_match
            r = evaluar_match({"oferta": _OFERTA_MOCK})
        assert isinstance(r["evaluacion"]["matches"], list)
        assert isinstance(r["evaluacion"]["gaps"], list)
        assert isinstance(r["evaluacion"]["excesos"], list)


# ══════════════════════════════════════════════════════════════════════════════
# buscar_empresa — web search mockeado, LLM mockeado
# ══════════════════════════════════════════════════════════════════════════════

_EMPRESA_JSON = '''{
  "descripcion": "TechCorp es una empresa de software B2B.",
  "cultura": "Cultura de autonomía y ownership.",
  "tecnologia": "Python, Go, Kubernetes",
  "pros": ["empresa en crecimiento", "tech stack moderno"],
  "contras": ["proceso de onboarding largo"],
  "fuentes": ["https://techcorp.com"]
}'''

_RESULTADOS_MOCK = [
    {"titulo": "TechCorp - About", "url": "https://techcorp.com", "snippet": "We build B2B software."},
    {"titulo": "TechCorp reviews", "url": "https://glassdoor.com/techcorp", "snippet": "Good culture."},
]

_OFERTA_EMPRESA = {
    "empresa": "TechCorp",
    "rol"    : "Senior Python Developer",
    "idioma" : "es",
}


class TestBuscarEmpresa:

    def test_retorna_empresa_info(self):
        with patch("app.nodes.buscar_empresa.buscar", return_value=_RESULTADOS_MOCK), \
             patch("app.nodes.buscar_empresa.get_llm", return_value=_mock_llm(_EMPRESA_JSON)):
            from app.nodes.buscar_empresa import buscar_empresa
            r = buscar_empresa({"oferta": _OFERTA_EMPRESA})
        assert "empresa_info" in r
        assert r["empresa_info"]["descripcion"] == "TechCorp es una empresa de software B2B."

    def test_listas_normalizadas(self):
        with patch("app.nodes.buscar_empresa.buscar", return_value=_RESULTADOS_MOCK), \
             patch("app.nodes.buscar_empresa.get_llm", return_value=_mock_llm(_EMPRESA_JSON)):
            from app.nodes.buscar_empresa import buscar_empresa
            r = buscar_empresa({"oferta": _OFERTA_EMPRESA})
        assert isinstance(r["empresa_info"]["pros"], list)
        assert isinstance(r["empresa_info"]["contras"], list)

    def test_sin_resultados_retorna_info_vacia(self):
        """Si la búsqueda no trae resultados, retorna info vacía sin levantar error."""
        with patch("app.nodes.buscar_empresa.buscar", return_value=[]):
            from app.nodes.buscar_empresa import buscar_empresa
            r = buscar_empresa({"oferta": _OFERTA_EMPRESA})
        assert "empresa_info" in r
        assert r.get("ruta") != "error"  # no es error fatal

    def test_sin_nombre_empresa_retorna_info_vacia(self):
        from app.nodes.buscar_empresa import buscar_empresa
        r = buscar_empresa({"oferta": {"empresa": "", "rol": "dev", "idioma": "es"}})
        assert "empresa_info" in r
        assert r.get("ruta") != "error"

    def test_llm_falla_retorna_info_vacia_no_error(self):
        """Si el LLM falla en la síntesis, retorna info vacía — no es fatal."""
        llm_falla = MagicMock()
        llm_falla.invoke.side_effect = Exception("LLM timeout")
        with patch("app.nodes.buscar_empresa.buscar", return_value=_RESULTADOS_MOCK), \
             patch("app.nodes.buscar_empresa.get_llm", return_value=llm_falla):
            from app.nodes.buscar_empresa import buscar_empresa
            r = buscar_empresa({"oferta": _OFERTA_EMPRESA})
        assert "empresa_info" in r
        assert r.get("ruta") != "error"


# ══════════════════════════════════════════════════════════════════════════════
# nodos de output — smoke tests con LLM mockeado
# Verifican que retornan el campo correcto y no levantan excepciones.
# ══════════════════════════════════════════════════════════════════════════════

_STATE_GAPS = {
    "oferta"    : {**_OFERTA_MOCK, "idioma": "es"},
    "evaluacion": {"score": 40, "matches": ["Python"], "gaps": ["Kubernetes", "Go"], "excesos": []},
}

_STATE_OVER = {
    "oferta"    : {**_OFERTA_MOCK, "nivel": "junior", "idioma": "es"},
    "evaluacion": {"score": 95, "matches": ["Python", "FastAPI"], "gaps": [], "excesos": ["seniority"]},
}

_STATE_RUBRO = {
    "oferta"    : {**_OFERTA_MOCK, "sector": "logística", "idioma": "es"},
    "evaluacion": {
        "score": 20, "fuera_de_rubro": True,
        "razon_fuera_de_rubro": "Empresa de logística sin aplicación tech.",
        "matches": [], "gaps": [], "excesos": [],
    },
    "chunks_cv" : _CHUNKS_MOCK,
}

_STATE_CARTA = {
    "oferta"      : {**_OFERTA_MOCK, "idioma": "es"},
    "evaluacion"  : {"score": 78, "matches": ["Python", "FastAPI"], "gaps": [], "excesos": []},
    "empresa_info": {"descripcion": "TechCorp B2B.", "cultura": "", "tecnologia": "", "pros": [], "contras": [], "fuentes": []},
    "chunks_cv"   : _CHUNKS_MOCK,
}


class TestExplicarGaps:

    def test_retorna_gaps_analisis(self):
        _GAPS_JSON = '{"resumen": "Faltan skills.", "gaps_criticos": ["Kubernetes"], "gaps_parciales": [], "como_cerrarlos": []}'
        with patch("app.nodes.explicar_gaps.get_llm", return_value=_mock_llm(_GAPS_JSON)):
            from app.nodes.explicar_gaps import explicar_gaps
            r = explicar_gaps(_STATE_GAPS)
        assert "gaps_analisis" in r
        assert isinstance(r["gaps_analisis"]["gaps_criticos"], list)

    def test_llm_falla_retorna_error(self):
        llm_falla = MagicMock()
        llm_falla.invoke.side_effect = Exception("timeout")
        with patch("app.nodes.explicar_gaps.get_llm", return_value=llm_falla):
            from app.nodes.explicar_gaps import explicar_gaps
            r = explicar_gaps(_STATE_GAPS)
        assert r.get("ruta") == "error"


class TestExplicarOverQual:

    def test_retorna_over_analisis(self):
        _OVER_JSON = '{"resumen": "Sobre-calificado.", "excesos_criticos": ["seniority"], "riesgos": ["aburrimiento"], "excepciones": "Si la empresa es muy buena."}'
        with patch("app.nodes.explicar_over_qual.get_llm", return_value=_mock_llm(_OVER_JSON)):
            from app.nodes.explicar_over_qual import explicar_over_qual
            r = explicar_over_qual(_STATE_OVER)
        assert "over_analisis" in r
        assert isinstance(r["over_analisis"]["riesgos"], list)

    def test_llm_falla_retorna_error(self):
        llm_falla = MagicMock()
        llm_falla.invoke.side_effect = Exception("timeout")
        with patch("app.nodes.explicar_over_qual.get_llm", return_value=llm_falla):
            from app.nodes.explicar_over_qual import explicar_over_qual
            r = explicar_over_qual(_STATE_OVER)
        assert r.get("ruta") == "error"


class TestExplicarFueraDeRubro:

    def test_retorna_rubro_analisis(self):
        _RUBRO_JSON = '{"resumen": "Empresa de logística.", "sector_oferta": "logística", "sector_perfil": "tech", "podria_aplicar": false, "razon_aplicar": null}'
        with patch("app.nodes.explicar_fuera_de_rubro.get_llm", return_value=_mock_llm(_RUBRO_JSON)):
            from app.nodes.explicar_fuera_de_rubro import explicar_fuera_de_rubro
            r = explicar_fuera_de_rubro(_STATE_RUBRO)
        assert "rubro_analisis" in r
        assert r["rubro_analisis"]["podria_aplicar"] is False

    def test_llm_falla_retorna_error(self):
        llm_falla = MagicMock()
        llm_falla.invoke.side_effect = Exception("timeout")
        with patch("app.nodes.explicar_fuera_de_rubro.get_llm", return_value=llm_falla):
            from app.nodes.explicar_fuera_de_rubro import explicar_fuera_de_rubro
            r = explicar_fuera_de_rubro(_STATE_RUBRO)
        assert r.get("ruta") == "error"


class TestGenerarCarta:

    def test_retorna_carta(self):
        carta_texto = "Estimado equipo de TechCorp,\n\nMe postulo con entusiasmo..."
        with patch("app.nodes.generar_carta.get_llm", return_value=_mock_llm(carta_texto)), \
             patch("app.nodes.generar_carta._get_llm_carta", return_value=_mock_llm(carta_texto)):
            from app.nodes.generar_carta import generar_carta
            r = generar_carta(_STATE_CARTA)
        assert "carta" in r
        assert len(r["carta"]) > 10

    def test_llm_falla_retorna_error(self):
        llm_falla = MagicMock()
        llm_falla.invoke.side_effect = Exception("timeout")
        with patch("app.nodes.generar_carta.get_llm", return_value=llm_falla), \
             patch("app.nodes.generar_carta._get_llm_carta", return_value=llm_falla):
            from app.nodes.generar_carta import generar_carta
            r = generar_carta(_STATE_CARTA)
        assert r.get("ruta") == "error"