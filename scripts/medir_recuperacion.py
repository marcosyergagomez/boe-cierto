"""Corre consultas fijas sobre un corpus en memoria e imprime una tabla."""

from __future__ import annotations

from qdrant_client import QdrantClient

from boe.rag.store import BoeVectorStore, LightHashEmbedder, fragmentar_texto

CORPUS = [
    (
        "BOE-A-2024-10761",
        "Modificaciones de los anexos del Protocolo del Mar Mediterraneo",
        "Tratado internacional sobre contaminacion marina. Ministerio de Asuntos Exteriores.",
    ),
    (
        "BOE-A-2024-10769",
        "Cese de la Embajadora de Espana en la Republica Argentina",
        "Real Decreto de cese. Ministerio de Asuntos Exteriores.",
    ),
    (
        "BOE-A-2024-10770",
        "Nombramiento de Embajadora de Espana en Gambia",
        "Real Decreto de nombramiento. Ministerio de Asuntos Exteriores.",
    ),
    (
        "BOE-A-2024-10782",
        "Nombramiento de personal investigador",
        "Resolucion de Funcion Publica. Empleo publico.",
    ),
    (
        "BOE-A-2026-22582",
        "Ayudas a pymes para adopcion de IA",
        "Se convocan subvenciones dirigidas a pymes tecnologicas en Espana durante 2026.",
    ),
]

CASOS = [
    ("BOE-A-2024-10761", "BOE-A-2024-10761", True),
    ("subvenciones pymes IA", "BOE-A-2026-22582", True),
    ("Embajadora Gambia", "BOE-A-2024-10770", True),
    ("cese Argentina", "BOE-A-2024-10769", True),
    ("personal investigador organismos", "BOE-A-2024-10782", True),
    ("Protocolo Mar Mediterraneo", "BOE-A-2024-10761", True),
    ("recetas de cocina medieval", None, False),
    ("como hacer pizza napolitana", None, False),
    ("formula quimica cafeina sintetica", None, False),
    ("pronostico del tiempo en Tokyo", None, False),
]


def main() -> None:
    store = BoeVectorStore(
        collection_name="medir",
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
                url_fuente=f"https://www.boe.es/diario_boe/txt.php?id={identificador}",
                contenido=f"{titulo}. {texto}",
            )
        )
    store.indexar_chunks(chunks)

    print("| Consulta | Top-1 | Score | ¿Pasa umbral 0,22? | Esperado |")
    print("| --- | --- | ---: | --- | --- |")
    aciertos = 0
    for consulta, esperado, debe_pasar in CASOS:
        hit = store.buscar_hibrido(consulta, top_k=1)[0]
        pasa = hit["score_hibrido"] >= 0.22
        top = hit["identificador_boe"]
        ok = (pasa == debe_pasar) and (esperado is None or top == esperado or not debe_pasar)
        if ok:
            aciertos += 1
        marca = "sí" if pasa else "no"
        print(
            f"| `{consulta}` | `{top}` | {hit['score_hibrido']:.3f} | {marca} | "
            f"{'recuperar ' + esperado if esperado else 'abstenerse'} |"
        )
    print()
    print(f"Aciertos de comportamiento: {aciertos}/{len(CASOS)}")


if __name__ == "__main__":
    main()
