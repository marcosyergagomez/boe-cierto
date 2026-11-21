"""Genera docs/corpus.json para la demo estática de GitHub Pages."""

from __future__ import annotations

import json
from pathlib import Path

from boe.rag.store import LightHashEmbedder, fragmentar_texto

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


def main() -> None:
    embedder = LightHashEmbedder()
    chunks = []
    for identificador, titulo, texto in CORPUS:
        for chunk in fragmentar_texto(
            identificador=identificador,
            titulo=titulo,
            fecha_boe="20240529",
            url_fuente=f"https://www.boe.es/diario_boe/txt.php?id={identificador}",
            contenido=f"{titulo}. {texto}",
        ):
            chunks.append(
                {
                    "identificador_boe": chunk.identificador_boe,
                    "titulo": chunk.titulo,
                    "fecha_boe": chunk.fecha_boe,
                    "url_fuente": chunk.url_fuente,
                    "texto": chunk.texto,
                    "vector": embedder.embed(chunk.texto),
                }
            )
    destino = Path(__file__).resolve().parents[1] / "docs" / "corpus.json"
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(
        json.dumps({"umbral": 0.22, "peso_vectorial": 0.65, "chunks": chunks}, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Escrito {destino} ({len(chunks)} fragmentos)")


if __name__ == "__main__":
    main()
