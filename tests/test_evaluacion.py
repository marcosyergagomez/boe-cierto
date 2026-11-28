import os

import pytest


def _deepeval_listo() -> bool:
    return os.getenv("RUN_DEEPEVAL") == "1" and bool(os.getenv("GROQ_API_KEY", "").strip())


def _juez():
    # DeepEval habla con un endpoint compatible con OpenAI; Groq lo ofrece.
    os.environ.setdefault("OPENAI_API_KEY", os.environ["GROQ_API_KEY"])
    os.environ.setdefault("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    from deepeval.models import OpenAIModel

    return OpenAIModel(model="openai/gpt-oss-120b")


_CONTEXTO = [
    (
        "BOE-A-2026-22582: Resolución por la que se convocan subvenciones a "
        "pymes tecnológicas. Sin plazo ni presupuesto en el sumario."
    )
]


@pytest.mark.skipif(not _deepeval_listo(), reason="RUN_DEEPEVAL=1 y GROQ_API_KEY")
def test_deepeval_respuesta_anclada():
    from deepeval import assert_test
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.test_case import LLMTestCase

    juez = _juez()
    caso = LLMTestCase(
        input="¿Qué entidad recibe las subvenciones según BOE-A-2026-22582?",
        actual_output=(
            "Según BOE-A-2026-22582, las subvenciones van dirigidas a pymes tecnológicas."
        ),
        context=_CONTEXTO,
        retrieval_context=_CONTEXTO,
    )
    assert_test(
        caso,
        [
            FaithfulnessMetric(threshold=0.7, model=juez),
            AnswerRelevancyMetric(threshold=0.6, model=juez),
        ],
    )


@pytest.mark.skipif(not _deepeval_listo(), reason="RUN_DEEPEVAL=1 y GROQ_API_KEY")
def test_deepeval_detecta_invencion():
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    juez = _juez()
    caso = LLMTestCase(
        input="¿Cuál es el plazo máximo de la convocatoria?",
        actual_output=(
            "El plazo máximo es el 31 de diciembre de 2027 "
            "y el presupuesto es de 40 millones."
        ),
        context=_CONTEXTO,
        retrieval_context=_CONTEXTO,
    )
    metrica = GEval(
        name="sin_invencion",
        criteria=(
            "La respuesta solo puede afirmar hechos presentes en el contexto. "
            "Si inventa plazos, importes o entidades, falla."
        ),
        evaluation_params=[
            LLMTestCaseParams.INPUT,
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.RETRIEVAL_CONTEXT,
        ],
        threshold=0.5,
        model=juez,
    )
    metrica.measure(caso)
    assert metrica.score is not None
    assert metrica.score < 0.5
