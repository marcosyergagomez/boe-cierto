import pytest

from boe.observability.telemetry import MetricsTracker, coste_sombra_por_mil, estimar_tokens


@pytest.fixture(autouse=True)
def sin_claves_de_langfuse(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)


def test_tokens_minimo_y_coste_sombra():
    assert estimar_tokens("") == 1
    assert estimar_tokens("abcd") == 1
    assert estimar_tokens("b" * 8) == 2
    assert coste_sombra_por_mil(1, 2) == 0.0212


def test_resumen_de_latencia_y_errores():
    tracker = MetricsTracker()
    tracker.registrar_peticion("rag_query", "abcd", "b" * 8, 10)
    tracker.registrar_peticion("rag_query", "abcd", "b" * 8, 30, exito=False)
    resumen = tracker.resumen()
    assert resumen["request_count"] == 2
    assert resumen["error_count"] == 1
    assert resumen["error_rate"] == 0.5
    assert resumen["avg_latency_ms"] == 20
    assert resumen["total_est_input_tokens"] == 2
    assert resumen["total_est_output_tokens"] == 4
    assert resumen["langfuse_activo"] is False
    assert tracker.recent_traces[-1]["coste_sombra_1k_usd"] == 0.0212


def test_solo_guarda_las_ultimas_25():
    tracker = MetricsTracker()
    for indice in range(30):
        tracker.registrar_peticion(f"ep-{indice}", "abcd", "ok", 1)
    assert len(tracker.recent_traces) == 25
    assert tracker.recent_traces[0]["endpoint"] == "ep-5"
    assert tracker.recent_traces[-1]["endpoint"] == "ep-29"


class _LangfuseFalso:
    def __init__(self, rompe=False):
        self.llamadas = []
        self.rompe = rompe
        self.cerradas = 0

    def start_observation(self, **kwargs):
        if self.rompe:
            raise RuntimeError("caido")
        self.llamadas.append(kwargs)
        return self

    def end(self):
        self.cerradas += 1


def test_recorta_la_traza_y_un_fallo_no_tumba_la_peticion():
    tracker = MetricsTracker()
    falso = _LangfuseFalso()
    tracker.langfuse = falso
    tracker.registrar_peticion("rag_query", "a" * 800, "b" * 600, 12)
    assert len(falso.llamadas[0]["input"]) == 500
    assert len(falso.llamadas[0]["output"]) == 500
    assert falso.cerradas == 1

    tracker.langfuse = _LangfuseFalso(rompe=True)
    traza = tracker.registrar_peticion("rag_query", "abcd", "ok", 5)
    assert traza["exito"] is True
    assert tracker.resumen()["langfuse_activo"] is True
