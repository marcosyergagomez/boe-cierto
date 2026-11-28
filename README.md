# BOE Cierto

Consulta el Boletín Oficial del Estado y solo responde si hay un fragmento del sumario que sostenga la respuesta. Si no lo hay, se abstiene. Cada respuesta útil lleva el identificador oficial (`BOE-A-…`) y el enlace a boe.es.

El modelo no habla libremente sobre normativa: primero recupera, luego decide si puede contestar.

## Demo

Recuperación híbrida y abstención en el navegador (mismo umbral 0,22 y el embedder ligero del repo):

**https://marcosyergagomez.github.io/boe-cierto/**

Prueba `Embajadora Gambia` (debe recuperar) y `recetas de cocina medieval` (debe abstenerse). El agente con Groq se arranca en local con `streamlit run ui/demo.py` o `ui/app.py`.

## Por qué

El BOE es la fuente. Un asistente que inventa plazos o ayudas no sirve. Aquí el sistema se construye alrededor de esa restricción, con el sumario abierto del BOE, recuperación híbrida, salida tipada, un agente con presupuesto y telemetría aunque operes en plan gratuito.

## Qué hace

```text
fecha YYYYMMDD
  → GET al sumario abierto del BOE
  → parseo defensivo (el JSON mezcla dicts y listas)
  → trozos de ~900 caracteres
  → índice en Qdrant (memoria local o Cloud)
  → consulta
       ├─ score < 0,22 → no llama al modelo
       └─ score ≥ 0,22 → respuesta con citas
  → opcional: agente con herramientas (buscar, ingerir, verificar)
```

La API expone `/health`, `/metrics`, ingesta, consulta RAG y análisis con agente. Streamlit habla con esa API. Hay límites de 5 / 10 / 6 peticiones por minuto para no quemar la cuota gratuita.

## Cómo está montado

Un código `BOE-A-2024-10761` no se recupera bien solo con vectores, así que la búsqueda mezcla similitud coseno (peso 0,65) con solape de tokens. Las palabras vacías (`de`, `el`, `la`…) no cuentan: si no, «cocina medieval» solapaba con «adopción de IA».

Si el mejor fragmento no llega a 0,22, la API dice que no hay evidencia y no gasta tokens. Las fichas Pydantic van sin valores por defecto, por si el proveedor de turno rechaza esquemas con defaults. El agente tiene tope de 4 herramientas, timeout de 15 s, registro de cada paso y backoff ante un 429; agotado el presupuesto, no llama a la red.

Groq free tiene techo de 8.000 TPM. Con ~3.000 tokens por consulta caben 2 por minuto, no 3, así que el fragmento es corto y la API lleva `slowapi`. El embedder por defecto es una huella determinista de 384 dims, sin PyTorch, para caber en 512 MB; `sentence-transformers` es opcional (`USE_SENTENCE_TRANSFORMERS=true`). `/metrics` estima tokens y un coste sombra de referencia (1,25 USD / M de entrada y 10 USD / M de salida) por 1.000 peticiones.

## Stack

Python 3.11+, FastAPI, Pydantic AI, Qdrant, Streamlit, Langfuse (opcional), DeepEval en CI (job aparte con Groq), Docker Compose, GitHub Actions.

Inferencia por defecto: Groq (`groq:openai/gpt-oss-120b`). Alternativa local: Ollama.

## Cómo arrancarlo

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
copy .env.example .env
```

Pon `GROQ_API_KEY` en `.env` si quieres respuestas del modelo. Sin clave puedes ingerir sumarios y comprobar la abstención. Sin Qdrant el índice se queda en memoria del proceso.

```powershell
pytest
ruff check src tests
uvicorn boe.api.main:app --port 8000
streamlit run ui/app.py
```

Demo local en un solo proceso (como en el Space):

```powershell
streamlit run ui/demo.py
```

O todo junto:

```powershell
docker compose up --build
```

API en `http://localhost:8000/docs`, interfaz en `http://localhost:8501`.

### Sin modelo

1. Baja el sumario de `20240529`.
2. Pregunta en modo Índice: `recetas de cocina medieval`.
3. Tiene que negarse a contestar (`is_answerable=false`).

### Con modelo

1. Misma fecha, modo Agente.
2. Pregunta: `Asuntos exteriores`.
3. Debería citar disposiciones de ese día (por ejemplo nombramientos del Ministerio de Asuntos Exteriores).

## Qué está hecho

- `src/boe/ingest/boe_client.py`: cliente GET del sumario y parseo ante nodos heterogéneos.
- `src/boe/extraction/extractor.py`: ficha tipada con Pydantic AI.
- `src/boe/rag/store.py`: fragmentación, embedder ligero y búsqueda híbrida.
- `src/boe/rag/pipeline.py`: RAG con umbral y citas.
- `src/boe/agent/assistant.py`: agente con tope, backoff y log de pasos.
- `src/boe/observability/telemetry.py`: latencia, tokens y coste sombra.
- `src/boe/api/main.py`: servicio con rate limiting y `/metrics`.
- `ui/app.py`, `ui/demo.py`, `Dockerfile`, `Dockerfile.space` y `docker-compose.yml`.
- `tests/`: parser, recuperación multi-consulta, abstención, DeepEval, tope del agente y API sin red.
- `scripts/medir_recuperacion.py`: tabla de scores sobre un corpus fijo.
- `.github/workflows/ci.yml`: `ruff`, pytest de recuperación y job DeepEval con `GROQ_API_KEY`.

## Medición

### Recuperación (embedder ligero, sin red)

Corpus fijo de 5 disposiciones. Umbral de abstención: 0,22. Corrida local:

```text
python scripts/medir_recuperacion.py
```

| Consulta | Top-1 | Score | ¿Pasa 0,22? | Esperado |
| --- | --- | ---: | --- | --- |
| `BOE-A-2024-10761` | `BOE-A-2024-10761` | 0.426 | sí | recuperar |
| `subvenciones pymes IA` | `BOE-A-2026-22582` | 0.713 | sí | recuperar |
| `Embajadora Gambia` | `BOE-A-2024-10770` | 0.584 | sí | recuperar |
| `cese Argentina` | `BOE-A-2024-10769` | 0.628 | sí | recuperar |
| `personal investigador organismos` | `BOE-A-2024-10782` | 0.512 | sí | recuperar |
| `Protocolo Mar Mediterraneo` | `BOE-A-2024-10761` | 0.696 | sí | recuperar |
| `recetas de cocina medieval` | — | 0.131 | no | abstenerse |
| `como hacer pizza napolitana` | — | 0.117 | no | abstenerse |
| `formula quimica cafeina sintetica` | — | 0.081 | no | abstenerse |
| `pronostico del tiempo en Tokyo` | — | 0.164 | no | abstenerse |

Aciertos de comportamiento en esa batería: **10/10**. Las mismas consultas viven en `tests/test_recuperacion_casos.py` y corren en CI en cada push.

Falso positivo conocido del embedder ligero: `alineacion de ruedas` marca ~0,26 sin solape léxico. Queda cubierto en test para no olvidarlo. En entrevista, la comparación justa es contra `sentence-transformers` (mismo umbral, misma batería).

### Agente (una fecha real del BOE)

Con el sumario del `20240529` (12 disposiciones) y la pregunta «Asuntos exteriores», el agente respondió en ~7,1 s, usó 2 herramientas y citó `BOE-A-2024-10770`, `BOE-A-2024-10769` y `BOE-A-2024-10761`. Coste sombra de esa petición, a 1.000 equivalentes: ~2,50 USD.

### DeepEval (CI)

Job `deepeval` en GitHub Actions: fidelidad + relevancia sobre una respuesta anclada al contexto, y un `GEval` que debe tumbar una invención de plazo/presupuesto. Usa Groq como juez (`openai/gpt-oss-120b`) vía endpoint compatible con OpenAI. Local:

```powershell
$env:RUN_DEEPEVAL=1
pytest -q tests/test_evaluacion.py
```

## Limitaciones

- Sin Qdrant Cloud el índice muere al apagar el proceso.
- Qdrant Cloud free no tiene SLA.
- Hay que ingerir la fecha antes de consultar, salvo que el agente baje el sumario por una fecha `YYYYMMDD` en la pregunta.
- El embedder ligero prioriza memoria frente a calidad semántica; para producción conviene `sentence-transformers`.
- No se publica un servicio abierto con la API gratuita de Gemini.
