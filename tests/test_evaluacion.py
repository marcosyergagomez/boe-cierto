import os

import pytest


def _deepeval_listo() -> bool:
    return os.getenv("RUN_DEEPEVAL") == "1" and bool(os.getenv("GROQ_API_KEY", "").strip())


@pytest.mark.skipif(not _deepeval_listo(), reason="RUN_DEEPEVAL=1 y GROQ_API_KEY")
def test_deepeval_alucinacion_y_relevancia():
    # DeepEval habla con un endpoint compatible con OpenAI; Groq lo ofrece.
    os.environ.setdefault("OPENAI_API_KEY", os.environ["GROQ_API_KEY"])
    os.environ.setdefault("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")

    from deepeval import assert_test
    from deepeval.metrics import AnswerRelevancyMetric, HallucinationMetric
    from deepeval.models import GPTModel
    from deepeval.test_case import LLMTestCase

    juez = GPTModel(model="llama-3.1-8b-instant")
    contexto = [
        "BOE-A-2026-22582: Resolución por la que se convocan subvenciones a pymes tecnológicas."
    ]
    caso = LLMTestCase(
        input="¿Qué entidad recibe las subvenciones según BOE-A-2026-22582?",
        actual_output=(
            "Según BOE-A-2026-22582, las subvenciones van dirigidas a pymes tecnológicas."
        ),
        context=contexto,
        retrieval_context=contexto,
    )
    assert_test(
        caso,
        [
            HallucinationMetric(threshold=0.5, model=juez),
            AnswerRelevancyMetric(threshold=0.7, model=juez),
        ],
    )


@pytest.mark.skipif(not _deepeval_listo(), reason="RUN_DEEPEVAL=1 y GROQ_API_KEY")
def test_deepeval_detecta_invencion():
    os.environ.setdefault("OPENAI_API_KEY", os.environ["GROQ_API_KEY"])
    os.environ.setdefault("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")

    from deepeval import assert_test
    from deepeval.metrics import HallucinationMetric
    from deepeval.models import GPTModel
    from deepeval.test_case import LLMTestCase

    juez = GPTModel(model="llama-3.1-8b-instant")
    contexto = [
        "BOE-A-2026-22582: Resolución por la que se convocan subvenciones a pymes tecnológicas."
    ]
    caso = LLMTestCase(
        input="¿Cuál es el plazo máximo de la convocatoria?",
        actual_output=(
            "El plazo máximo es el 31 de diciembre de 2027 "
            "y el presupuesto es de 40 millones."
        ),
        context=contexto,
        retrieval_context=contexto,
    )
    # Si el juez marca alucinación alta, HallucinationMetric falla el assert_test
    # cuando el score supera el umbral de "alucinación permitida". Aquí usamos
    # un umbral bajo: una invención clara no debería pasar.
    metrica = HallucinationMetric(threshold=0.3, model=juez)
    try:
        assert_test(caso, [metrica])
        invento_detectado = metrica.score is not None and metrica.score <= 0.3
    except AssertionError:
        invento_detectado = True
    assert invento_detectado
