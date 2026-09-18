from boe.ingest.boe_client import extraer_items


def test_disposicion_anidada():
    muestra = {
        "diario": {
            "seccion": {
                "nombre": "I. Disposiciones generales",
                "departamento": {
                    "nombre": "Ministerio de Transformacion Digital",
                    "epigrafe": {
                        "item": {
                            "identificador": "BOE-A-2026-22582",
                            "titulo": "Resolucion por la que se convocan ayudas a pymes de IA.",
                            "url_pdf": "/boe/dias/2026/10/28/pdfs/BOE-A-2026-22582.pdf",
                        }
                    },
                },
            }
        }
    }
    items = extraer_items(muestra, "20261028")
    assert len(items) == 1
    assert items[0].identificador == "BOE-A-2026-22582"
    assert items[0].departamento == "Ministerio de Transformacion Digital"
    assert items[0].seccion == "I. Disposiciones generales"
    assert items[0].url_html == "https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-22582"
    assert items[0].fecha_boe == "20261028"


def test_sumario_con_listas_no_se_queda_el_epigrafe():
    ministerio = "MINISTERIO DE ASUNTOS EXTERIORES, UNIÓN EUROPEA Y COOPERACIÓN"
    muestra = {
        "sumario": {
            "diario": [
                {
                    "sumario_diario": {
                        "identificador": "BOE-S-2024-130",
                        "url_pdf": {"texto": "https://www.boe.es/boe/dias/2024/05/29/pdfs/BOE-S-2024-130.pdf"},
                    },
                    "seccion": [
                        {
                            "nombre": "I. Disposiciones generales",
                            "departamento": [
                                {
                                    "nombre": ministerio,
                                    "epigrafe": [
                                        {
                                            "nombre": "Tratados internacionales",
                                            "item": {
                                                "identificador": "BOE-A-2024-10761",
                                                "titulo": "Modificaciones de los anexos.",
                                                "url_pdf": {
                                                    "texto": (
                                                        "https://www.boe.es/boe/dias/2024/05/29/"
                                                        "pdfs/BOE-A-2024-10761.pdf"
                                                    )
                                                },
                                            },
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                }
            ]
        }
    }
    items = extraer_items(muestra, "20240529")
    assert len(items) == 1
    assert items[0].identificador == "BOE-A-2024-10761"
    assert items[0].departamento == ministerio
    assert items[0].seccion == "I. Disposiciones generales"
    assert items[0].url_pdf.endswith("BOE-A-2024-10761.pdf")


def test_anuncio_colgado_del_departamento():
    ministerio = "MINISTERIO DE HACIENDA"
    muestra = {
        "seccion": {
            "nombre": "V. Anuncios. - A. Contratación del Sector Público",
            "departamento": {
                "codigo": "9585",
                "nombre": ministerio,
                "item": {
                    "identificador": "BOE-B-2024-19480",
                    "titulo": "Anuncio de formalización de contratos.",
                    "url_pdf": {"texto": "https://www.boe.es/x.pdf"},
                    "url_html": "https://www.boe.es/diario_boe/txt.php?id=BOE-B-2024-19480",
                },
            },
        }
    }
    items = extraer_items(muestra, "20240529")
    assert len(items) == 1
    assert items[0].identificador == "BOE-B-2024-19480"
    assert items[0].departamento == ministerio
    assert items[0].seccion.startswith("V. Anuncios")
