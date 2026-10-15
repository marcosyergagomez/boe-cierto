import asyncio
import json
import logging
import os
from dataclasses import dataclass, field

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, RunContext

from boe.ingest.boe_client import BoeOpenDataClient
from boe.rag.pipeline import BoeRagPipeline
from boe.rag.store import BoeVectorStore, fragmentar_texto

log = logging.getLogger(__name__)

LIMITE_ALCANZADO = (
    "LIMITE_ALCANZADO: Presupuesto de herramientas agotado. "
    "Redacta la respuesta final con lo que ya tienes."
)


@dataclass
class AgentDeps:
    store: BoeVectorStore
    boe_client: BoeOpenDataClient
    max_tool_calls: int = 4
    tool_calls_used: int = 0
    step_logs: list[dict] = field(default_factory=list)

    def registrar_paso(self, herramienta: str, detalle: str) -> None:
        self.tool_calls_used += 1
        evento = {
            "paso": self.tool_calls_used,
            "herramienta": herramienta,
            "detalle": detalle,
        }
        self.step_logs.append(evento)
        log.info("AGENT_STEP %s", json.dumps(evento, ensure_ascii=False))

    def reiniciar_registro(self) -> None:
        self.tool_calls_used = 0
        self.step_logs.clear()


class AgentAnalysisResponse(BaseModel):
    resumen_respuesta: str = Field(description="Respuesta para el usuario, solo con lo consultado.")
    disposiciones_consultadas: list[str] = Field(
        description="Códigos BOE vistos durante la ejecución."
    )
    estado_completitud: str = Field(
        description="Si la tarea terminó, o se paró por falta de datos o por el límite de pasos."
    )


def _sin_presupuesto(deps: AgentDeps) -> str | None:
    if deps.tool_calls_used >= deps.max_tool_calls:
        return LIMITE_ALCANZADO
    return None


def _fecha_yyyymmdd(fecha: str) -> bool:
    return len(fecha) == 8 and fecha.isdigit()


async def buscar_indice(deps: AgentDeps, consulta: str) -> str:
    corte = _sin_presupuesto(deps)
    if corte:
        return corte
    deps.registrar_paso("buscar_indice_local", f"consulta={consulta}")
    resultados = deps.store.buscar_hibrido(consulta, top_k=4)
    if not resultados:
        return "Sin coincidencias en el índice local."
    return json.dumps(resultados, ensure_ascii=False)


async def ingestar_sumario(deps: AgentDeps, fecha: str) -> str:
    corte = _sin_presupuesto(deps)
    if corte:
        return corte
    if not _fecha_yyyymmdd(fecha):
        raise ModelRetry("La fecha tiene que ser YYYYMMDD, ocho dígitos.")
    deps.registrar_paso("ingestar_boe_por_fecha", f"fecha={fecha}")
    items = await deps.boe_client.obtener_sumario(fecha, limite=15)
    if not items:
        return f"No hubo disposiciones recuperables en el BOE para {fecha}."
    chunks = []
    for item in items:
        contenido = f"{item.titulo}. Sección: {item.seccion}. Departamento: {item.departamento}."
        chunks.extend(
            fragmentar_texto(
                identificador=item.identificador,
                titulo=item.titulo,
                fecha_boe=item.fecha_boe,
                url_fuente=item.url_html,
                contenido=contenido,
            )
        )
    n = deps.store.indexar_chunks(chunks)
    return f"Indexados {n} fragmentos de {len(items)} disposiciones para {fecha}."


async def verificar_respuesta(deps: AgentDeps, pregunta: str) -> str:
    corte = _sin_presupuesto(deps)
    if corte:
        return corte
    deps.registrar_paso("verificar_respuesta_rag", f"pregunta={pregunta}")
    rag = BoeRagPipeline(store=deps.store)
    resultado = await rag.responder(pregunta, top_k=3)
    return json.dumps(resultado, ensure_ascii=False)


def construir_agente_boe(modelo: str | None = None) -> Agent[AgentDeps, AgentAnalysisResponse]:
    nombre = modelo or os.getenv("LLM_MODEL", "groq:openai/gpt-oss-120b")
    agent: Agent[AgentDeps, AgentAnalysisResponse] = Agent(
        nombre,
        deps_type=AgentDeps,
        output_type=AgentAnalysisResponse,
        retries=2,
        tool_timeout=15.0,
        defer_model_check=True,
        instructions=(
            "Tienes un presupuesto corto de herramientas. "
            "Primero busca en el índice local. "
            "Si no hay nada y la pregunta trae una fecha YYYYMMDD, "
            "baja el sumario de ese día y vuelve a buscar. "
            "Para cuando tengas citas o se acabe el presupuesto."
        ),
    )

    @agent.tool
    async def buscar_indice_local(ctx: RunContext[AgentDeps], consulta: str) -> str:
        """Busca disposiciones ya indexadas."""
        return await buscar_indice(ctx.deps, consulta)

    @agent.tool
    async def ingestar_boe_por_fecha(ctx: RunContext[AgentDeps], fecha_yyyymmdd: str) -> str:
        """Descarga el sumario del BOE para una fecha YYYYMMDD y lo indexa."""
        return await ingestar_sumario(ctx.deps, fecha_yyyymmdd)

    @agent.tool
    async def verificar_respuesta_rag(ctx: RunContext[AgentDeps], pregunta: str) -> str:
        """Comprueba si el índice basta para responder, con el umbral de abstención."""
        return await verificar_respuesta(ctx.deps, pregunta)

    return agent


def _es_cuota(exc: Exception) -> bool:
    texto = str(exc)
    return "429" in texto or "RESOURCE_EXHAUSTED" in texto or "Too Many Requests" in texto


async def ejecutar_agente_con_backoff(
    pregunta: str,
    deps: AgentDeps,
    max_reintentos_429: int = 3,
    modelo: str | None = None,
) -> dict:
    agente = construir_agente_boe(modelo)
    espera_base = 2.0
    for intento in range(max_reintentos_429 + 1):
        try:
            resultado = await agente.run(pregunta, deps=deps)
        except Exception as exc:
            if _es_cuota(exc) and intento < max_reintentos_429:
                espera = espera_base * (2**intento)
                log.warning("El modelo respondió 429; reintento en %.1f s", espera)
                deps.reiniciar_registro()
                await asyncio.sleep(espera)
                continue
            raise
        return {
            "respuesta": resultado.output.model_dump(),
            "pasos_ejecutados": list(deps.step_logs),
            "total_herramientas": deps.tool_calls_used,
        }
