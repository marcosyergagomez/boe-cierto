import pytest
from pydantic import ValidationError

from boe.extraction.extractor import DisposicionEstructurada


def test_categoria_inventada():
    with pytest.raises(ValidationError):
        DisposicionEstructurada(
            identificador="BOE-A-2024-10761",
            ambito_tematico="inventado",
            organismo_emisor="Ministerio de Asuntos Exteriores",
            resumen_ejecutivo="Modificación de un tratado. Sin cifras nuevas.",
            impacto_ciudadano_empresa="bajo",
            palabras_clave=["tratado", "mediterraneo"],
        )
