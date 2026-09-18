import logging
from dataclasses import dataclass

import httpx

log = logging.getLogger(__name__)

SUMARIO_URL = "https://www.boe.es/datosabiertos/api/boe/sumario/{fecha}"
HTML_DISPOSICION = "https://www.boe.es/diario_boe/txt.php?id={identificador}"


@dataclass(frozen=True)
class BoeItemRaw:
    identificador: str
    titulo: str
    departamento: str
    seccion: str
    url_pdf: str
    url_html: str
    fecha_boe: str


def _texto(valor, defecto=""):
    if isinstance(valor, dict):
        if "#text" in valor:
            valor = valor["#text"]
        elif "texto" in valor:
            valor = valor["texto"]
        else:
            return defecto
    if valor is None:
        return defecto
    return str(valor).strip()


def extraer_items(nodo, fecha, seccion="General", departamento="Sin especificar"):
    """Recorre el JSON del sumario. Un nodo puede ser dict o lista."""
    if isinstance(nodo, list):
        items = []
        for elem in nodo:
            items.extend(extraer_items(elem, fecha, seccion, departamento))
        return items
    if not isinstance(nodo, dict):
        return []

    nombre = _texto(nodo.get("nombre") or nodo.get("@nombre"))
    if nombre and "departamento" in nodo:
        seccion = nombre
    elif nombre and "epigrafe" in nodo:
        departamento = nombre
    elif nombre and "item" in nodo and "codigo" in nodo:
        # Anuncio colgado del organismo. El epígrafe también tiene item y nombre,
        # pero no trae codigo, así que no pisa al ministerio.
        departamento = nombre

    items = []
    if "identificador" in nodo and "titulo" in nodo:
        identificador = _texto(nodo.get("identificador"))
        titulo = _texto(nodo.get("titulo"))
        if identificador and titulo:
            url_html = _texto(nodo.get("url_html"))
            if not url_html:
                url_html = HTML_DISPOSICION.format(identificador=identificador)
            items.append(
                BoeItemRaw(
                    identificador=identificador,
                    titulo=titulo,
                    departamento=departamento,
                    seccion=seccion,
                    url_pdf=_texto(nodo.get("url_pdf")),
                    url_html=url_html,
                    fecha_boe=fecha,
                )
            )

    for valor in nodo.values():
        if isinstance(valor, (dict, list)):
            items.extend(extraer_items(valor, fecha, seccion, departamento))
    return items


def _data_del_cuerpo(cuerpo):
    if not isinstance(cuerpo, dict):
        return None
    data = cuerpo.get("data")
    if data:
        return data
    response = cuerpo.get("response")
    if isinstance(response, dict):
        return response.get("data") or None
    return None


class BoeOpenDataClient:
    """Cliente del sumario oficial. Solo GET. Sin clave."""

    def __init__(self, timeout=15.0):
        self.timeout = timeout

    async def obtener_sumario(self, fecha, limite=25):
        url = SUMARIO_URL.format(fecha=fecha)
        async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=True) as cliente:
            respuesta = await cliente.get(url, headers={"Accept": "application/json"})
        if respuesta.status_code == 404:
            log.warning("No hay sumario del BOE para %s", fecha)
            return []
        respuesta.raise_for_status()
        data = _data_del_cuerpo(respuesta.json())
        if not data:
            log.info("Sumario sin data para %s", fecha)
            return []
        return extraer_items(data, fecha)[:limite]
