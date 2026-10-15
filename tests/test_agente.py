import asyncio
import logging

import pytest
from pydantic_ai import ModelRetry
from qdrant_client import QdrantClient

from boe.agent.assistant import (
    AgentAnalysisResponse,
    AgentDeps,
    buscar_indice,
    ejecutar_agente_con_backoff,
    ingestar_sumario,
)
from boe.ingest.boe_client import BoeItemRaw
from boe.rag.store import BoeVectorStore, LightHashEmbedder


class ClienteFalso:
    def __init__(self):
        self.fechas = []

    async def obtener_sumario(self, fecha, limite=25):
        self.fechas.append((fecha, limite))
        return [
            BoeItemRaw(
                identificador="BOE-A-2024-10761",
                titulo="Ayudas a pymes para adopcion de IA",
                departamento="Ministerio de Hacienda",
                seccion="I. Disposiciones generales",
                url_pdf="https://www.boe.es/x.pdf",
                url_html="https://www.boe.es/diario_boe/txt.php?id=BOE-A-2024-10761",
                fecha_boe=fecha,
            )
        ]


def _deps(cliente=None, max_tool_calls=4):
    store = BoeVectorStore(
        collection_name="test_agente",
        embedder=LightHashEmbedder(),
        client=QdrantClient(":memory:"),
    )
    return AgentDeps(
        store=store,
        boe_client=cliente or ClienteFalso(),
        max_tool_calls=max_tool_calls,
    )


def test_fecha_invalida_no_llama_al_cliente():
    cliente = ClienteFalso()
    deps = _deps(cliente)
    with pytest.raises(ModelRetry, match="YYYYMMDD"):
        asyncio.run(ingestar_sumario(deps, "2024-05-29"))
    assert cliente.fechas == []


def test_tope_no_llama_al_cliente():
    cliente = ClienteFalso()
    deps = _deps(cliente, max_tool_calls=1)
    deps.tool_calls_used = 1
    texto = asyncio.run(ingestar_sumario(deps, "20240529"))
    assert texto.startswith("LIMITE_ALCANZADO")
    assert cliente.fechas == []


def test_ingesta_indexa_titulo_seccion_y_departamento():
    cliente = ClienteFalso()
    deps = _deps(cliente)
    texto = asyncio.run(ingestar_sumario(deps, "20240529"))
    assert "Indexados" in texto
    assert cliente.fechas == [("20240529", 15)]
    hits = deps.store.buscar_hibrido("BOE-A-2024-10761", top_k=1)
    assert hits[0]["identificador_boe"] == "BOE-A-2024-10761"
    assert "Ministerio de Hacienda" in hits[0]["texto"]
    assert "I. Disposiciones generales" in hits[0]["texto"]
    assert deps.step_logs[0]["herramienta"] == "ingestar_boe_por_fecha"
    assert deps.step_logs[0]["paso"] == 1


def test_busqueda_vacia_queda_en_el_registro(caplog):
    caplog.set_level(logging.INFO)
    deps = _deps()
    texto = asyncio.run(buscar_indice(deps, "recetas de cocina medieval"))
    assert texto == "Sin coincidencias en el índice local."
    assert deps.step_logs[0]["herramienta"] == "buscar_indice_local"
    assert "buscar_indice_local" in caplog.text


class _AgenteFalso:
    def __init__(self, fallos):
        self.fallos = fallos
        self.llamadas = 0

    async def run(self, pregunta, deps=None):
        self.llamadas += 1
        if self.llamadas <= self.fallos:
            raise RuntimeError("HTTP 429 Too Many Requests")
        return _Salida(
            AgentAnalysisResponse(
                resumen_respuesta="Listo.",
                disposiciones_consultadas=["BOE-A-2024-10761"],
                estado_completitud="completo",
            )
        )


class _Salida:
    def __init__(self, output):
        self.output = output


def test_reintenta_429_y_limpia_el_registro(monkeypatch):
    esperas = []

    async def dormir(segundos):
        esperas.append(segundos)

    monkeypatch.setattr("boe.agent.assistant.asyncio.sleep", dormir)
    monkeypatch.setattr(
        "boe.agent.assistant.construir_agente_boe",
        lambda modelo=None: _AgenteFalso(fallos=1),
    )
    deps = _deps()
    deps.registrar_paso("buscar_indice_local", "consulta=previa")
    resultado = asyncio.run(ejecutar_agente_con_backoff("¿hay ayudas?", deps))
    assert esperas == [2.0]
    assert resultado["respuesta"]["resumen_respuesta"] == "Listo."
    assert resultado["pasos_ejecutados"] == []
    assert deps.tool_calls_used == 0


def test_un_error_distinto_no_espera(monkeypatch):
    esperas = []

    async def dormir(segundos):
        esperas.append(segundos)

    class Agente:
        async def run(self, pregunta, deps=None):
            raise RuntimeError("conexión cerrada")

    monkeypatch.setattr("boe.agent.assistant.asyncio.sleep", dormir)
    monkeypatch.setattr("boe.agent.assistant.construir_agente_boe", lambda modelo=None: Agente())
    deps = _deps()
    deps.registrar_paso("buscar_indice_local", "consulta=previa")
    with pytest.raises(RuntimeError, match="conexión cerrada"):
        asyncio.run(ejecutar_agente_con_backoff("¿hay ayudas?", deps))
    assert esperas == []
    assert deps.step_logs[0]["detalle"] == "consulta=previa"
