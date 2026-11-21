"""Varias consultas sobre el mismo índice. Sin modelo y sin red."""

from qdrant_client import QdrantClient

from boe.rag.store import BoeVectorStore, LightHashEmbedder, fragmentar_texto

URL = "https://www.boe.es/diario_boe/txt.php?id={}"

CORPUS = [
    (
        "BOE-A-2024-10761",
        "Modificaciones de los anexos del Protocolo del Mar Mediterraneo",
        "Tratado internacional sobre contaminacion marina. Ministerio de Asuntos Exteriores.",
    ),
    (
        "BOE-A-2024-10769",
        "Cese de la Embajadora de Espana en la Republica Argentina",
        "Real Decreto de cese. Ministerio de Asuntos Exteriores, Union Europea y Cooperacion.",
    ),
    (
        "BOE-A-2024-10770",
        "Nombramiento de Embajadora de Espana en Gambia",
        "Real Decreto de nombramiento. Ministerio de Asuntos Exteriores.",
    ),
    (
        "BOE-A-2024-10782",
        "Nombramiento de personal investigador de organismos publicos",
        "Resolucion de la Secretaria de Estado de Funcion Publica. Empleo publico.",
    ),
    (
        "BOE-A-2026-22582",
        "Ayudas a pymes para adopcion de IA",
        "Se convocan subvenciones dirigidas a pymes tecnologicas en Espana durante 2026.",
    ),
]


def _store_cargado():
    store = BoeVectorStore(
        collection_name="test_casos",
        embedder=LightHashEmbedder(),
        client=QdrantClient(":memory:"),
    )
    chunks = []
    for identificador, titulo, texto in CORPUS:
        chunks.extend(
            fragmentar_texto(
                identificador=identificador,
                titulo=titulo,
                fecha_boe="20240529",
                url_fuente=URL.format(identificador),
                contenido=f"{titulo}. {texto}",
            )
        )
    store.indexar_chunks(chunks)
    return store


def test_varios_identificadores_salen_en_top1():
    store = _store_cargado()
    for identificador, _, _ in CORPUS:
        hits = store.buscar_hibrido(identificador, top_k=1)
        assert hits[0]["identificador_boe"] == identificador
        assert hits[0]["score_hibrido"] >= 0.35


def test_consultas_tematicas_recuperan_lo_esperado():
    store = _store_cargado()
    casos = [
        ("subvenciones pymes IA", "BOE-A-2026-22582", 0.22),
        ("Embajadora Gambia", "BOE-A-2024-10770", 0.22),
        ("cese Argentina", "BOE-A-2024-10769", 0.22),
        ("personal investigador organismos", "BOE-A-2024-10782", 0.22),
        ("Protocolo Mar Mediterraneo contaminacion", "BOE-A-2024-10761", 0.22),
    ]
    for consulta, esperado, umbral in casos:
        hits = store.buscar_hibrido(consulta, top_k=3)
        ids = [h["identificador_boe"] for h in hits]
        assert esperado in ids
        mejor = next(h for h in hits if h["identificador_boe"] == esperado)
        assert mejor["score_hibrido"] >= umbral


def test_consultas_irrelevantes_quedan_bajo_el_umbral():
    store = _store_cargado()
    for consulta in (
        "recetas de cocina medieval",
        "como hacer pizza napolitana",
        "formula quimica cafeina sintetica",
        "pronostico del tiempo en Tokyo",
    ):
        hits = store.buscar_hibrido(consulta, top_k=1)
        assert hits[0]["score_lexico"] == 0.0
        assert hits[0]["score_hibrido"] < 0.22


def test_falso_positivo_conocido_del_embedder_ligero():
    """LightHash puede pasar el umbral sin solape léxico. Queda documentado."""
    store = _store_cargado()
    hits = store.buscar_hibrido("alineacion de ruedas", top_k=1)
    assert hits[0]["score_lexico"] == 0.0
    assert hits[0]["score_hibrido"] >= 0.22
