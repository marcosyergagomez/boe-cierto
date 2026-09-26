import hashlib
import math
import os
import re
import uuid
from dataclasses import dataclass
from typing import Protocol

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

EMBEDDING_DIM = 384
# "de" sale en casi todos los títulos. Si cuenta, "cocina medieval"
# solapa con "adopción de IA".
_VACIAS = {
    "a",
    "al",
    "de",
    "del",
    "el",
    "en",
    "la",
    "las",
    "los",
    "o",
    "para",
    "por",
    "que",
    "se",
    "un",
    "una",
    "y",
}
_TOKEN = re.compile(r"[a-z0-9áéíóúñ-]+", re.IGNORECASE)


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...


class LightHashEmbedder:
    """Huella determinista, sin PyTorch."""

    def __init__(self, dim=EMBEDDING_DIM):
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            trozos = [token]
            if len(token) >= 3:
                trozos.extend(token[i : i + 3] for i in range(len(token) - 2))
            for trozo in trozos:
                digest = hashlib.blake2b(trozo.encode("utf-8"), digest_size=4).digest()
                indice = int.from_bytes(digest, "little") % self.dim
                vector[indice] += 1.0
        norma = math.sqrt(sum(valor * valor for valor in vector)) or 1.0
        return [valor / norma for valor in vector]


class LocalSentenceEmbedder:
    """Solo si USE_SENTENCE_TRANSFORMERS=true y hay RAM de sobra."""

    def __init__(self, model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"):
        from sentence_transformers import SentenceTransformer

        self.dim = EMBEDDING_DIM
        self._modelo = SentenceTransformer(model_name)

    def embed(self, text: str) -> list[float]:
        return self._modelo.encode(text, normalize_embeddings=True).tolist()


def crear_embedder():
    activo = os.getenv("USE_SENTENCE_TRANSFORMERS", "false").lower() == "true"
    if activo:
        return LocalSentenceEmbedder()
    return LightHashEmbedder()


def _tokens(texto: str) -> set[str]:
    return {token for token in _TOKEN.findall(texto.lower()) if token not in _VACIAS}


@dataclass(frozen=True)
class ChunkDocumento:
    chunk_id: str
    identificador_boe: str
    titulo: str
    fecha_boe: str
    url_fuente: str
    texto: str
    chunk_index: int


def fragmentar_texto(
    identificador,
    titulo,
    fecha_boe,
    url_fuente,
    contenido,
    chunk_chars=900,
    overlap_chars=150,
):
    texto = " ".join(contenido.split())
    if not texto:
        return []
    chunks = []
    inicio = 0
    indice = 0
    while inicio < len(texto):
        fin = inicio + chunk_chars
        raw_id = f"{identificador}_{indice}"
        chunk_id = str(uuid.UUID(hashlib.md5(raw_id.encode("utf-8")).hexdigest()))
        chunks.append(
            ChunkDocumento(
                chunk_id=chunk_id,
                identificador_boe=identificador,
                titulo=titulo,
                fecha_boe=fecha_boe,
                url_fuente=url_fuente,
                texto=texto[inicio:fin],
                chunk_index=indice,
            )
        )
        if fin >= len(texto):
            break
        inicio = fin - overlap_chars
        indice += 1
    return chunks


class BoeVectorStore:
    """Qdrant Cloud si hay URL y clave. Si no, memoria."""

    def __init__(self, collection_name=None, embedder=None, client=None):
        if collection_name is None:
            collection_name = os.getenv("QDRANT_COLLECTION", "boe_disposiciones")
        self.collection_name = collection_name
        self.embedder = embedder or crear_embedder()
        if client is not None:
            self.client = client
        else:
            url = os.getenv("QDRANT_URL")
            api_key = os.getenv("QDRANT_API_KEY")
            if url and api_key:
                self.client = QdrantClient(url=url, api_key=api_key, timeout=15)
            else:
                self.client = QdrantClient(":memory:")
        self._asegurar_coleccion()

    def _asegurar_coleccion(self):
        nombres = {coleccion.name for coleccion in self.client.get_collections().collections}
        if self.collection_name in nombres:
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(size=self.embedder.dim, distance=Distance.COSINE),
        )

    def indexar_chunks(self, chunks):
        if not chunks:
            return 0
        puntos = [
            PointStruct(
                id=chunk.chunk_id,
                vector=self.embedder.embed(chunk.texto),
                payload={
                    "identificador_boe": chunk.identificador_boe,
                    "titulo": chunk.titulo,
                    "fecha_boe": chunk.fecha_boe,
                    "url_fuente": chunk.url_fuente,
                    "texto": chunk.texto,
                    "chunk_index": chunk.chunk_index,
                },
            )
            for chunk in chunks
        ]
        self.client.upsert(collection_name=self.collection_name, points=puntos)
        return len(puntos)

    def buscar_hibrido(self, consulta, top_k=4, peso_vectorial=0.65):
        vector = self.embedder.embed(consulta)
        candidatos = self.client.query_points(
            collection_name=self.collection_name,
            query=vector,
            limit=max(top_k * 3, 10),
            with_payload=True,
        ).points
        tokens_consulta = _tokens(consulta)
        puntuados = []
        for punto in candidatos:
            payload = punto.payload or {}
            texto_doc = " ".join(
                str(payload.get(campo, ""))
                for campo in ("identificador_boe", "titulo", "texto")
            )
            tokens_doc = _tokens(texto_doc)
            if tokens_consulta:
                solape = len(tokens_consulta & tokens_doc) / len(tokens_consulta)
            else:
                solape = 0.0
            raw = float(punto.score or 0.0)
            score_vector = 0.0 if math.isnan(raw) else max(0.0, raw)
            score_hibrido = (peso_vectorial * score_vector) + ((1.0 - peso_vectorial) * solape)
            puntuados.append(
                {
                    "identificador_boe": payload.get("identificador_boe", "desconocido"),
                    "titulo": payload.get("titulo", ""),
                    "fecha_boe": payload.get("fecha_boe", ""),
                    "url_fuente": payload.get("url_fuente", ""),
                    "texto": payload.get("texto", ""),
                    "score_vector": round(score_vector, 4),
                    "score_lexico": round(solape, 4),
                    "score_hibrido": round(score_hibrido, 4),
                }
            )
        puntuados.sort(key=lambda item: item["score_hibrido"], reverse=True)
        return puntuados[:top_k]
