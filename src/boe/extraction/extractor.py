import os
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import Agent

from boe.ingest.boe_client import BoeItemRaw


class DisposicionEstructurada(BaseModel):
    """Sin valores por defecto en el esquema."""

    identificador: str = Field(description="Identificador oficial, por ejemplo BOE-A-2024-10761.")
    ambito_tematico: Literal[
        "subvenciones_ayudas",
        "empleo_publico",
        "fiscalidad_economia",
        "regulacion_tecnica",
        "nombramientos_otros",
    ] = Field(description="Categoría principal de la disposición.")
    organismo_emisor: str = Field(description="Ministerio, organismo o entidad emisora.")
    resumen_ejecutivo: str = Field(
        description=(
            "Resumen en español de como mucho 40 palabras. "
            "Sin plazos ni cifras que no estén en el título o el departamento."
        )
    )
    impacto_ciudadano_empresa: Literal["alto", "medio", "bajo"] = Field(
        description="Impacto práctico sobre empresas o ciudadanos."
    )
    palabras_clave: list[str] = Field(
        description="Entre 2 y 5 términos en minúsculas.",
        min_length=2,
        max_length=5,
    )


def construir_extractor(modelo: str | None = None) -> Agent[None, DisposicionEstructurada]:
    nombre = modelo or os.getenv("LLM_MODEL", "groq:openai/gpt-oss-120b")
    return Agent(
        nombre,
        output_type=DisposicionEstructurada,
        retries=2,
        defer_model_check=True,
        instructions=(
            "Eres un analista del BOE. Clasifica la disposición solo con los metadatos "
            "que te paso. No inventes plazos ni cifras que no estén en el título o el "
            "departamento. El resumen no pasa de 40 palabras. Las palabras clave van en "
            "minúsculas, entre 2 y 5."
        ),
    )


async def extraer_disposicion(
    item: BoeItemRaw,
    agente: Agent[None, DisposicionEstructurada] | None = None,
):
    extractor = agente or construir_extractor()
    prompt = (
        f"Identificador: {item.identificador}\n"
        f"Fecha: {item.fecha_boe}\n"
        f"Sección: {item.seccion}\n"
        f"Departamento: {item.departamento}\n"
        f"Título oficial: {item.titulo}"
    )
    resultado = await extractor.run(prompt)
    return resultado.output
