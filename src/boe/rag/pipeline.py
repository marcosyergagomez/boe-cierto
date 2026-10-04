import os

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from boe.rag.store import BoeVectorStore


class CitaFuente(BaseModel):
    identificador_boe: str = Field(description="Código oficial BOE citado.")
    url_fuente: str = Field(description="Enlace oficial en boe.es.")
    score_hibrido: float = Field(description="Relevancia del fragmento.")


class RagAnswer(BaseModel):
    answer: str = Field(description="Respuesta sacada solo de los fragmentos.")
    is_answerable: bool = Field(description="True solo si los fragmentos bastan para responder.")
    citas: list[CitaFuente] = Field(description="Fuentes oficiales usadas.")


def construir_agente_rag(modelo: str | None = None) -> Agent[None, RagAnswer]:
    nombre = modelo or os.getenv("LLM_MODEL", "groq:openai/gpt-oss-120b")
    return Agent(
        nombre,
        output_type=RagAnswer,
        retries=2,
        defer_model_check=True,
        instructions=(
            "Responde solo con los fragmentos que te paso. "
            "Si no bastan, is_answerable es false y no inventes la respuesta. "
            "Cita el identificador BOE de cada fragmento que uses."
        ),
    )


class BoeRagPipeline:
    """Si ningún fragmento llega al umbral, no llama al modelo."""

    def __init__(self, store: BoeVectorStore, min_score_threshold=0.22, modelo: str | None = None):
        self.store = store
        self.min_score_threshold = min_score_threshold
        self.agent = construir_agente_rag(modelo)

    async def responder(self, pregunta, top_k=4):
        fragmentos = self.store.buscar_hibrido(pregunta, top_k=top_k)
        relevantes = [
            frag for frag in fragmentos if frag["score_hibrido"] >= self.min_score_threshold
        ]
        if not relevantes:
            return {
                "answer": (
                    "No hay disposiciones del BOE con relevancia suficiente para responder. "
                    f"El umbral es {self.min_score_threshold}."
                ),
                "is_answerable": False,
                "citas": [],
                "fragmentos_evaluados": fragmentos,
            }

        bloques = []
        for frag in relevantes:
            bloques.append(
                f"[{frag['identificador_boe']} | score={frag['score_hibrido']} | "
                f"{frag['url_fuente']}]\n"
                f"{frag['titulo']}\n"
                f"{frag['texto']}"
            )
        prompt = "Fragmentos:\n" + "\n\n".join(bloques) + f"\n\nPregunta: {pregunta}"
        resultado = await self.agent.run(prompt)
        salida = resultado.output
        return {
            "answer": salida.answer,
            "is_answerable": salida.is_answerable,
            "citas": [cita.model_dump() for cita in salida.citas],
            "fragmentos_evaluados": relevantes,
        }
