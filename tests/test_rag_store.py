from qdrant_client import QdrantClient

from boe.rag.store import BoeVectorStore, LightHashEmbedder, fragmentar_texto

URL = "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-22582"


def _store_con_la_ayuda():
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
    assert store.indexar_chunks(chunks) == 1
    return store


def test_recuperacion_hibrida_y_umbral():
    store = _store_con_la_ayuda()
    relevantes = store.buscar_hibrido("BOE-A-2026-22582 subvenciones pymes", top_k=1)
    assert len(relevantes) == 1
    assert relevantes[0]["identificador_boe"] == "BOE-A-2026-22582"
    assert relevantes[0]["score_hibrido"] >= 0.35

    irrelevantes = store.buscar_hibrido("recetas de cocina medieval", top_k=1)
    assert irrelevantes[0]["score_lexico"] == 0.0
    assert irrelevantes[0]["score_hibrido"] < 0.22
