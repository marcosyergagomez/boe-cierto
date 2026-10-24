import logging
import os
import time
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

# Tarifa de referencia comercial (<=200K): no es lo que cobra Groq free.
USD_POR_MILLON_ENTRADA = 1.25
USD_POR_MILLON_SALIDA = 10.0


def estimar_tokens(texto: str) -> int:
    return max(1, len(texto) // 4)


def coste_sombra_por_mil(tokens_entrada: int, tokens_salida: int) -> float:
    por_peticion = (tokens_entrada / 1_000_000) * USD_POR_MILLON_ENTRADA
    por_peticion += (tokens_salida / 1_000_000) * USD_POR_MILLON_SALIDA
    return round(por_peticion * 1000, 4)


def _cliente_langfuse():
    publica = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    secreta = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    if not publica or not secreta:
        return None
    try:
        from langfuse import Langfuse

        return Langfuse(
            public_key=publica,
            secret_key=secreta,
            host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com"),
        )
    except Exception as exc:
        log.warning("Langfuse no arranca: %s", exc)
        return None


@dataclass
class MetricsTracker:
    request_count: int = 0
    error_count: int = 0
    total_latency_ms: float = 0.0
    total_est_input_tokens: int = 0
    total_est_output_tokens: int = 0
    recent_traces: list = field(default_factory=list)
    langfuse: object | None = None

    def __post_init__(self) -> None:
        if self.langfuse is None:
            self.langfuse = _cliente_langfuse()

    def registrar_peticion(
        self,
        endpoint: str,
        entrada: str,
        salida: str,
        latencia_ms: float,
        exito: bool = True,
    ) -> dict:
        self.request_count += 1
        if not exito:
            self.error_count += 1
        self.total_latency_ms += latencia_ms
        tokens_entrada = estimar_tokens(entrada)
        tokens_salida = estimar_tokens(salida)
        self.total_est_input_tokens += tokens_entrada
        self.total_est_output_tokens += tokens_salida
        traza = {
            "timestamp": round(time.time(), 2),
            "endpoint": endpoint,
            "latencia_ms": round(latencia_ms, 2),
            "input_tokens_est": tokens_entrada,
            "output_tokens_est": tokens_salida,
            "coste_sombra_1k_usd": coste_sombra_por_mil(tokens_entrada, tokens_salida),
            "exito": exito,
        }
        self.recent_traces.append(traza)
        self.recent_traces = self.recent_traces[-25:]
        self._enviar(endpoint, entrada, salida, latencia_ms, traza)
        return traza

    def _enviar(self, endpoint, entrada, salida, latencia_ms, traza) -> None:
        if self.langfuse is None:
            return
        try:
            observacion = self.langfuse.start_observation(
                name=endpoint,
                as_type="generation",
                model=os.getenv("LLM_MODEL", "groq:openai/gpt-oss-120b"),
                input=entrada[:500],
                output=salida[:500],
                metadata={
                    "latencia_ms": latencia_ms,
                    "coste_sombra_1k_usd": traza["coste_sombra_1k_usd"],
                },
            )
            observacion.end()
        except Exception as exc:
            log.warning("No se pudo enviar la traza: %s", exc)

    def resumen(self) -> dict:
        if self.request_count:
            media = self.total_latency_ms / self.request_count
            tasa_error = self.error_count / self.request_count
        else:
            media = 0.0
            tasa_error = 0.0
        return {
            "request_count": self.request_count,
            "error_count": self.error_count,
            "error_rate": round(tasa_error, 4),
            "avg_latency_ms": round(media, 2),
            "total_est_input_tokens": self.total_est_input_tokens,
            "total_est_output_tokens": self.total_est_output_tokens,
            "langfuse_activo": self.langfuse is not None,
        }
