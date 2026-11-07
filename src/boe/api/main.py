import json
import os
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from boe.agent.assistant import AgentDeps, ejecutar_agente_con_backoff
from boe.ingest.boe_client import BoeOpenDataClient
from boe.observability.telemetry import MetricsTracker
from boe.rag.pipeline import BoeRagPipeline
from boe.rag.store import BoeVectorStore, fragmentar_texto

load_dotenv()


class IngestRequest(BaseModel):
    fecha_yyyymmdd: str = Field(pattern=r"^\d{8}$")
    limite: int = Field(default=10, ge=1, le=30)


class QueryRequest(BaseModel):
    pregunta: str = Field(min_length=4, max_length=500)
    top_k: int = Field(default=4, ge=1, le=8)


def _aviso_sin_clave_groq() -> str | None:
    modelo = os.getenv("LLM_MODEL", "groq:openai/gpt-oss-120b")
    if modelo.startswith("groq:") and not os.getenv("GROQ_API_KEY", "").strip():
        return (
            "Falta GROQ_API_KEY. Copia .env.example a .env, pon la clave de "
            "https://console.groq.com/keys y reinicia la API del puerto 8001."
        )
    return None


def _fallo_del_modelo(exc: Exception) -> str | None:
    texto = str(exc)
    bajo = texto.lower()
    if (
        isinstance(exc, ImportError)
        or "no module named 'groq'" in bajo
        or "pydantic-ai-slim[groq]" in bajo
    ):
        return (
            "Falta el paquete groq. En el proyecto: "
            'pip install "pydantic-ai[groq]" y reinicia la API.'
        )
    aviso = _aviso_sin_clave_groq()
    if aviso and ("api key" in bajo or "authentication" in bajo or "unauthorized" in bajo):
        return aviso
    if "api key" in bajo or "authentication" in bajo or "unauthorized" in bajo:
        return "El modelo rechazó la clave. Revisa GROQ_API_KEY en .env y reinicia la API."
    return None


def crear_app(
    store: BoeVectorStore | None = None,
    cliente: BoeOpenDataClient | None = None,
    pipeline: BoeRagPipeline | None = None,
    tracker: MetricsTracker | None = None,
    ejecutar=ejecutar_agente_con_backoff,
) -> FastAPI:
    if store is None:
        store = BoeVectorStore()
    if cliente is None:
        cliente = BoeOpenDataClient()
    if pipeline is None:
        pipeline = BoeRagPipeline(store=store)
    if tracker is None:
        tracker = MetricsTracker()

    limiter = Limiter(key_func=get_remote_address)
    app = FastAPI(
        title="BOE Cierto",
        version="0.1.0",
        description="Consulta el BOE y solo responde con evidencia citada.",
    )
    app.state.limiter = limiter
    app.state.tracker = tracker
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics() -> dict:
        return tracker.resumen()

    @app.post("/api/v1/ingest")
    @limiter.limit("5/minute")
    async def ingest_boe(request: Request, body: IngestRequest) -> dict:
        t0 = time.perf_counter()
        items = await cliente.obtener_sumario(body.fecha_yyyymmdd, limite=body.limite)
        chunks = []
        for item in items:
            contenido = (
                f"{item.titulo}. Sección: {item.seccion}. Departamento: {item.departamento}."
            )
            chunks.extend(
                fragmentar_texto(
                    identificador=item.identificador,
                    titulo=item.titulo,
                    fecha_boe=item.fecha_boe,
                    url_fuente=item.url_html,
                    contenido=contenido,
                )
            )
        total = store.indexar_chunks(chunks)
        lat = (time.perf_counter() - t0) * 1000
        tracker.registrar_peticion("ingest", body.fecha_yyyymmdd, f"chunks={total}", lat)
        return {
            "fecha": body.fecha_yyyymmdd,
            "disposiciones": len(items),
            "chunks_indexados": total,
        }

    @app.post("/api/v1/query")
    @limiter.limit("10/minute")
    async def query_rag(request: Request, body: QueryRequest) -> dict:
        t0 = time.perf_counter()
        try:
            res = await pipeline.responder(body.pregunta, top_k=body.top_k)
        except Exception as exc:
            lat = (time.perf_counter() - t0) * 1000
            tracker.registrar_peticion("rag_query", body.pregunta, "error", lat, exito=False)
            detalle = _fallo_del_modelo(exc)
            if detalle:
                raise HTTPException(status_code=503, detail=detalle) from exc
            raise
        lat = (time.perf_counter() - t0) * 1000
        traza = tracker.registrar_peticion(
            "rag_query",
            body.pregunta,
            json.dumps(res, ensure_ascii=False),
            lat,
            exito=True,
        )
        res["telemetria"] = traza
        return res

    @app.post("/api/v1/agent/analyze")
    @limiter.limit("6/minute")
    async def analyze_agent(request: Request, body: QueryRequest) -> dict:
        aviso = _aviso_sin_clave_groq()
        if aviso and ejecutar is ejecutar_agente_con_backoff:
            raise HTTPException(status_code=503, detail=aviso)
        t0 = time.perf_counter()
        deps = AgentDeps(store=store, boe_client=cliente, max_tool_calls=4)
        try:
            res = await ejecutar(body.pregunta, deps)
        except Exception as exc:
            lat = (time.perf_counter() - t0) * 1000
            tracker.registrar_peticion(
                "agent_analyze", body.pregunta, "error", lat, exito=False
            )
            detalle = _fallo_del_modelo(exc)
            if detalle:
                raise HTTPException(status_code=503, detail=detalle) from exc
            raise
        lat = (time.perf_counter() - t0) * 1000
        traza = tracker.registrar_peticion(
            "agent_analyze",
            body.pregunta,
            json.dumps(res, ensure_ascii=False),
            lat,
            exito=True,
        )
        res["telemetria"] = traza
        return res

    return app


app = crear_app()
