"""Interfaz autocontenida: API + Streamlit en el mismo proceso (para Spaces)."""

from __future__ import annotations

import os
import threading
import time

import httpx
import streamlit as st
import uvicorn


def _arrancar_api() -> None:
    uvicorn.run("boe.api.main:app", host="127.0.0.1", port=8000, log_level="warning")


@st.cache_resource
def _api_en_marcha() -> str:
    hilo = threading.Thread(target=_arrancar_api, daemon=True)
    hilo.start()
    base = "http://127.0.0.1:8000"
    for _ in range(60):
        try:
            if httpx.get(f"{base}/health", timeout=1.0).status_code == 200:
                return base
        except Exception:
            time.sleep(0.25)
    return base


API_URL = os.getenv("API_URL") or _api_en_marcha()

st.set_page_config(page_title="BOE Cierto", layout="wide")
st.title("BOE Cierto")
st.caption("Solo responde si el sumario del BOE sostiene la respuesta.")

if "resultado_sumario" not in st.session_state:
    st.session_state.resultado_sumario = None

with st.sidebar:
    st.header("Sumario")
    fecha = st.text_input("Fecha (YYYYMMDD)", value="20240529")
    if st.button("Bajar sumario"):
        with st.spinner("Bajando el sumario del BOE..."):
            with httpx.Client(timeout=30.0) as client:
                respuesta = client.post(
                    f"{API_URL}/api/v1/ingest",
                    json={"fecha_yyyymmdd": fecha, "limite": 12},
                )
        if respuesta.status_code == 200:
            st.session_state.resultado_sumario = respuesta.json()
        else:
            try:
                detalle = respuesta.json().get("detail", respuesta.text)
            except Exception:
                detalle = respuesta.text
            st.session_state.resultado_sumario = {
                "error": f"Error {respuesta.status_code}: {detalle}"
            }

    st.header("Métricas")
    if st.button("Ver métricas"):
        with httpx.Client(timeout=10.0) as client:
            respuesta = client.get(f"{API_URL}/metrics")
        if respuesta.status_code == 200:
            st.json(respuesta.json())
        else:
            st.error(f"Error {respuesta.status_code}: {respuesta.text[:300]}")

if st.session_state.resultado_sumario:
    datos = st.session_state.resultado_sumario
    if "error" in datos:
        st.error(datos["error"])
    else:
        st.success(
            f"Sumario {datos['fecha']}: {datos['disposiciones']} disposiciones, "
            f"{datos['chunks_indexados']} fragmentos en el índice."
        )

modo = st.radio("Modo", ["Índice", "Agente"], horizontal=True)
pregunta = st.text_input("Consulta", placeholder="Escribe aquí. El texto gris no cuenta.")
if st.button("Consultar"):
    if not pregunta.strip():
        st.warning(
            "Escribe la consulta. El texto gris del cuadro es un ejemplo, no una pregunta."
        )
        st.stop()
    ruta = "/api/v1/query" if modo == "Índice" else "/api/v1/agent/analyze"
    with st.spinner("Consultando..."):
        with httpx.Client(timeout=60.0) as client:
            respuesta = client.post(f"{API_URL}{ruta}", json={"pregunta": pregunta})
    if respuesta.status_code != 200:
        try:
            detalle = respuesta.json().get("detail", respuesta.text)
        except Exception:
            detalle = respuesta.text
        st.error(f"Error {respuesta.status_code}: {detalle}")
    else:
        data = respuesta.json()
        st.subheader("Respuesta")
        if "answer" in data:
            st.write(data["answer"])
            st.metric("Respondible con evidencia", str(data["is_answerable"]))
            st.json(data.get("citas", []))
            with st.expander("Fragmentos"):
                st.json(data.get("fragmentos_evaluados", []))
        else:
            st.json(data.get("respuesta", {}))
            with st.expander("Pasos del agente"):
                st.json(data.get("pasos_ejecutados", []))
        if "telemetria" in data:
            tele = data["telemetria"]
            st.caption(
                f"Latencia: {tele['latencia_ms']} ms | "
                f"Tokens (entrada/salida): {tele['input_tokens_est']}/"
                f"{tele['output_tokens_est']} | "
                f"Coste sombra / 1.000: ${tele['coste_sombra_1k_usd']}"
            )
