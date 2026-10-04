import asyncio

from qdrant_client import QdrantClient

from boe.rag.pipeline import BoeRagPipeline, CitaFuente, RagAnswer
from boe.rag.store import BoeVectorStore, LightHashEmbedder, fragmentar_texto

URL = "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-22582"


class _Salida:
    def __init__(self, output):
        self.output = output


def _pipeline():
    store = BoeVectorStore(
        collection_name="test_boe",
        embedder=LightHashEmbedder(),
        client=QdrantClient(":memory:"),
    )
    chunks = fragmentar_texto(
        identificador="BOE-A-2026-22582",
        titulo="Ayudas a pymes para adopcion de IA",
        fecha_boe="20261028",
        url_fuente=URL,
        contenido=(
            "Se convocan subvenciones dirigidas a pymes tecnologicas en Espana durante 2026."
        ),
    )
    store.indexar_chunks(chunks)
    return BoeRagPipeline(store=store)


def test_se_abstiene_sin_llamar_al_modelo():
    pipeline = _pipeline()

    async def no_correr(*args, **kwargs):
        raise AssertionError("el modelo no se llama por debajo del umbral")

    pipeline.agent.run = no_correr
    resultado = asyncio.run(pipeline.responder("recetas de cocina medieval"))
    assert resultado["is_answerable"] is False
    assert resultado["citas"] == []
    assert "0.22" in resultado["answer"]
    assert resultado["fragmentos_evaluados"][0]["score_hibrido"] < 0.22


def test_con_evidencia_pasa_el_identificador():
    pipeline = _pipeline()
    vistos = []

    async def falso_run(prompt, *args, **kwargs):
        vistos.append(prompt)
        return _Salida(
            RagAnswer(
                answer="Hay subvenciones para pymes.",
                is_answerable=True,
                citas=[
                    CitaFuente(
                        identificador_boe="BOE-A-2026-22582",
                        url_fuente=URL,
                        score_hibrido=0.8,
                    )
                ],
            )
        )

    pipeline.agent.run = falso_run
    resultado = asyncio.run(pipeline.responder("BOE-A-2026-22582 subvenciones pymes"))
    assert vistos
    assert "BOE-A-2026-22582" in vistos[0]
    assert resultado["is_answerable"] is True
    assert resultado["citas"][0]["identificador_boe"] == "BOE-A-2026-22582"
