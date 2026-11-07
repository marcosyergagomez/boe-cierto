from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from boe.api.main import app, crear_app
from boe.ingest.boe_client import BoeItemRaw
from boe.observability.telemetry import MetricsTracker
from boe.rag.pipeline import BoeRagPipeline
from boe.rag.store import BoeVectorStore, LightHashEmbedder


class ClienteFalso:
    def __init__(self, items=None):
        self.fechas = []
        self.items = items or []

    async def obtener_sumario(self, fecha, limite=25):
        self.fechas.append((fecha, limite))
        return self.items


class PipelineRoto:
    async def responder(self, pregunta, top_k=4):
        raise RuntimeError("fallo de prueba")


def _store():
    return BoeVectorStore(
        collection_name="test_api",
        embedder=LightHashEmbedder(),
        client=QdrantClient(":memory:"),
    )


def test_health_sin_ingesta():
    cliente = TestClient(app)
    assert cliente.get("/health").json() == {"status": "ok"}
    assert cliente.get("/metrics").json()["request_count"] == 0


def test_consulta_vacia_no_llama_al_modelo():
    tracker = MetricsTracker()
    aplicacion = crear_app(store=_store(), tracker=tracker, pipeline=BoeRagPipeline(store=_store()))
    cliente = TestClient(aplicacion)
    respuesta = cliente.post("/api/v1/query", json={"pregunta": "ayudas a pymes"})
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["is_answerable"] is False
    assert cuerpo["citas"] == []
    assert "telemetria" in cuerpo
    assert tracker.resumen()["request_count"] == 1
    assert tracker.resumen()["error_count"] == 0


def test_ingesta_con_cliente_falso():
    item = BoeItemRaw(
        identificador="BOE-A-2024-10761",
        titulo="Ayudas a pymes para adopcion de IA",
        departamento="Ministerio de Hacienda",
        seccion="I. Disposiciones generales",
        url_pdf="https://www.boe.es/x.pdf",
        url_html="https://www.boe.es/diario_boe/txt.php?id=BOE-A-2024-10761",
        fecha_boe="20240529",
    )
    falso = ClienteFalso([item])
    tracker = MetricsTracker()
    store = _store()
    aplicacion = crear_app(store=store, cliente=falso, tracker=tracker)
    cliente = TestClient(aplicacion)
    respuesta = cliente.post(
        "/api/v1/ingest",
        json={"fecha_yyyymmdd": "20240529", "limite": 10},
    )
    assert respuesta.status_code == 200
    assert respuesta.json()["disposiciones"] == 1
    assert respuesta.json()["chunks_indexados"] == 1
    assert falso.fechas == [("20240529", 10)]
    hits = store.buscar_hibrido("BOE-A-2024-10761", top_k=1)
    assert "Ministerio de Hacienda" in hits[0]["texto"]
    assert tracker.resumen()["request_count"] == 1


def test_fecha_y_pregunta_cortas():
    aplicacion = crear_app(store=_store(), cliente=ClienteFalso(), tracker=MetricsTracker())
    cliente = TestClient(aplicacion)
    assert cliente.post("/api/v1/ingest", json={"fecha_yyyymmdd": "2024-05-29"}).status_code == 422
    assert cliente.post("/api/v1/query", json={"pregunta": "abc"}).status_code == 422


def test_un_fallo_cuenta_como_error():
    tracker = MetricsTracker()
    aplicacion = crear_app(store=_store(), pipeline=PipelineRoto(), tracker=tracker)
    cliente = TestClient(aplicacion, raise_server_exceptions=False)
    respuesta = cliente.post("/api/v1/query", json={"pregunta": "ayudas a pymes"})
    assert respuesta.status_code == 500
    assert tracker.resumen()["error_count"] == 1


async def _agente_sin_groq(pregunta, deps, max_reintentos_429=3, modelo=None):
    raise ImportError(
        "Please install the `groq` package to use the Groq provider, "
        'you can use the `groq` optional group — `pip install "pydantic-ai-slim[groq]"`'
    )


def test_falta_groq_devuelve_503():
    tracker = MetricsTracker()
    aplicacion = crear_app(
        store=_store(),
        cliente=ClienteFalso(),
        tracker=tracker,
        ejecutar=_agente_sin_groq,
    )
    cliente = TestClient(aplicacion)
    respuesta = cliente.post("/api/v1/agent/analyze", json={"pregunta": "Asuntos exteriores"})
    assert respuesta.status_code == 503
    assert "groq" in respuesta.json()["detail"].lower()
    assert tracker.resumen()["error_count"] == 1


def test_el_sexto_ingest_recibe_429():
    aplicacion = crear_app(store=_store(), cliente=ClienteFalso(), tracker=MetricsTracker())
    cliente = TestClient(aplicacion)
    codigos = []
    for _ in range(6):
        respuesta = cliente.post("/api/v1/ingest", json={"fecha_yyyymmdd": "20240529"})
        codigos.append(respuesta.status_code)
    assert codigos[:5] == [200, 200, 200, 200, 200]
    assert codigos[5] == 429


async def _agente_falso(pregunta, deps, max_reintentos_429=3, modelo=None):
    return {
        "respuesta": {
            "resumen_respuesta": "Sin disposiciones.",
            "disposiciones_consultadas": [],
            "estado_completitud": "sin datos",
        },
        "pasos_ejecutados": [{"paso": 1, "herramienta": "buscar_indice_local", "detalle": "vacio"}],
        "total_herramientas": 1,
    }


def test_el_agente_devuelve_pasos_y_telemetria():
    tracker = MetricsTracker()
    aplicacion = crear_app(
        store=_store(),
        cliente=ClienteFalso(),
        tracker=tracker,
        ejecutar=_agente_falso,
    )
    cliente = TestClient(aplicacion)
    respuesta = cliente.post(
        "/api/v1/agent/analyze",
        json={"pregunta": "ayudas a pymes"},
    )
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert cuerpo["respuesta"]["estado_completitud"] == "sin datos"
    assert cuerpo["pasos_ejecutados"][0]["herramienta"] == "buscar_indice_local"
    assert cuerpo["telemetria"]["endpoint"] == "agent_analyze"
    assert tracker.resumen()["error_count"] == 0
