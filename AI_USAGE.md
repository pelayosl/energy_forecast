# Uso de IA

## IA dentro del sistema

| Campo | Valor |
|---|---|
| Proveedor | **NVIDIA API Catalog** (`https://integrate.api.nvidia.com/v1`) con `huggingface_hub.InferenceClient(base_url=...)` |
| Modelo | `nvidia/nemotron-3.5-super-vl-120b-a12b` (`NVIDIA_MODEL`), tarea `chat_completion` |
| Para qué | Redactar la explicación de la previsión a partir de un resumen numérico (`ForecastSummary`). No calcula cifras |
| Tests y CI | `AI_PROVIDER=mock`: plantilla determinista, sin red ni clave |
| Si falla | `/forecast` usa el texto del mock; `/explain` devuelve 502/504 |
| Límites | `max_tokens=400`, *timeout* de 20 s; `POST /forecast` y `/explain` comparten 6 llamadas por minuto (paso 6.4) |

- **Por qué no Hugging Face:** el modelo del curso no tenía proveedor de inferencia activo (noviembre de 2026) y las
  cuentas gratuitas ya no traen créditos. NVIDIA es gratuito para prototipos y admite el mismo `InferenceClient`.
- **Ajustes tras probarlo:** razonamiento desactivado (gastaba 196 de 200 tokens y cortaba la respuesta); respuesta
  vacía o cortada = fallo del proveedor; se quitan los bloques `<think>`.
- La clave (`NVIDIA_API_KEY`) solo está en `.env`, ignorado por git.

## IA como asistente de desarrollo

- **Proyecto II:** asistentes de código para librerías desconocidas, tests, revisión de capas y documentación.
- **Proyecto III:** Claude Code (`claude-opus-5-5`, extensión de VS Code) en todos los pasos, con el protocolo de
  [`DEVELOPMENT_PLAN.md`](DEVELOPMENT_PLAN.md) §6: plan → tests primero → implementación → `/code-review` → entrada
  aquí. **El usuario decide** los cambios de contrato y de diseño y hace todos los commits, push y PR.
- Criterio: nada generado por la IA se acepta sin revisarlo y pasar los tests.

### Herramientas

| Herramienta | Para qué | Paso |
|---|---|---|
| Claude Code (`claude-opus-5-5`) | Código, tests y documentación de todos los pasos; subagentes para las reviews | Todos |
| `/code-review` (integrado) | Review del diff de cada paso y, en el 6.4, de todo el proyecto desde `591a240` | Todos |
| `/security-review` (integrado) | Pensado para el 6.4; no arrancó (el clon no tiene `origin/HEAD`) y la revisión fue manual | 6.4 |
| Skills oficiales de FastAPI y Streamlit | Convenciones de la versión instalada; se ignoran los consejos que chocan con D2/D4 | 1.0, 3.0 |
| Skills propias `step-start` / `step-finish` | Abrir y cerrar cada paso con el mismo protocolo (`.claude/skills/`) | 0.2 en adelante |
| Plugin de Render (MCP) | Blueprint, variables de entorno, *deploys* y logs del despliegue | 5.0–5.6 |
| `gh` (solo lectura) | Estado de PRs y de los workflows de CI | Todos |
| `npx @mermaid-js/mermaid-cli` | Exportar el diagrama del sistema a SVG/PNG, sin dependencia nueva | 6.1 |

### Flujo agéntico

- **Contexto:** [`AGENTS.md`](AGENTS.md) es la única fuente para cualquier agente (comandos, capas, convenciones y
  lo que nunca debe hacer); `CLAUDE.md` lo importa y añade lo propio de Claude Code.
- **Permisos** (`.claude/settings.json`): sin preguntar solo lo de lectura (`git status/diff/log`, `gh pr/run view`)
  y `pytest`; `.env` denegado para `Read` y `Edit`; todo lo demás pide permiso. Lección: denegar `Read` no cubre la
  shell, y dos subagentes de review leyeron líneas no secretas de `.env` con `grep` (6.3, 6.4).
- **Hook:** tras cada `Write`/`Edit` corre la suite rápida en segundo plano y solo avisa si falla. El agente editó
  muchas veces con scripts (para conservar los finales de línea CRLF/LF), que no lo disparan: por eso cada paso se
  cierra lanzando la suite a mano.
- **Ramas y commits:** una rama por fase (`phase0/…` a `phase6/release`) y una PR por fase a `main`; uno o varios
  commits por paso, siempre hechos por el usuario con el plan de commits que deja el agente.
- **Decisiones:** el agente recomienda con opciones y el usuario elige; las entradas con "Decisiones del usuario"
  las registran (contratos, fuentes de datos, despliegue, encuadre de negocio, límites de gasto).
- **Review:** cada paso termina con `/code-review` sobre su diff; lo real se corrige con un test que falla antes, y
  lo rechazado queda anotado con el motivo.

### Aceptado y rechazado

| | Ejemplos |
|---|---|
| **Aceptado tras revisarlo** | Casi todo el código, los tests y los borradores de la documentación; la mayoría de hallazgos de las reviews, cada uno con su test |
| **Rechazado de las herramientas** | Skills comunitarias y CodeRabbit; de las skills oficiales, FastAPI Cloud, CLI `fastapi`, uv, OpenTelemetry, SQLModel, `st.connection` y `secrets.toml` |
| **Rechazado de las reviews** | Hallazgos que eran de pasos posteriores o describían código ya cambiado (4 en el 6.4); quitar `ApiClient.forecast` (lo usan los tests); el bloqueo común del límite de llamadas (decisión del usuario) |
| **Cambiado por el usuario** | El encuadre de negocio (operación del día en curso, no mercado diario), límite de llamadas en vez de token, sin guion de demo (la presentación ya se hizo) |

**Errores del propio agente** (anotados en cada paso): afirmaciones sin comprobar en borradores de la
documentación, lanzar tests de pago sin `-m "not integration"`, finales de línea mezclados que inflaban los diffs, y
producir material (guion y capturas de la demo) sin preguntar si seguía haciendo falta.

## Registro por paso (Proyecto III)

### 2026-11-23 — Preparación y plan
- Copia del Proyecto II como base (350 tests en verde), análisis del enunciado y plan con decisiones D1–D7, que el
  usuario aceptó.
- Corregido: la ruta `../../dsia-dataset` heredada apuntaba fuera del repo; la muestra de un año se copió a `data/`.

### 2026-11-23 — Skills y herramientas
- Aceptado: skills oficiales de FastAPI y Streamlit, `gh` y las integradas (`/code-review`, `/security-review`, `run`,
  `dataviz`, `update-config`, `skill-creator`); plugin de Render a decidir en el 5.0.
- Rechazado: skills comunitarias (las oficiales siguen la versión instalada), CodeRabbit (envía el código a un
  tercero), plugins Data y GitHub MCP (innecesarios).

### 0.2 — Contexto del agente, permisos y hook
- Hecho: `AGENTS.md` (+ `CLAUDE.md`), lectura de `.env` denegada, hook de tests rápidos en segundo plano, skills
  `step-start` / `step-finish`.
- Ajustado: el hook de la plantilla usaba `jq` (no instalado en Windows) → Python. La review vio que
  `Bash(git branch*)` permitía `git branch -D`.
- Decisión del usuario: el agente no hace commits, push ni PR.

### 0.3–0.5 — Limpieza, dependencias y CI
- Hecho: rutas del Proyecto II eliminadas; dependencias acotadas en `requirements.txt` + `requirements-dev.txt`; CI con
  cobertura ≥ 80 % y job de integración.
- Pospuesto: `ruff` (dependencia sin aprobar); tests con red real fuera del CI.
- Verificación: venv limpio con Python 3.12, 350 passed, cobertura 95,5 %.

### 1.0 — Skill de FastAPI
- Instalada con `--copy` (el enlace simbólico fallaba en Windows y apuntaba a `.venv/`). Se ignoran sus consejos de
  FastAPI Cloud, CLI `fastapi`, uv, OpenTelemetry y SQLModel (chocan con D2/D4).

### 1.1 — Errores uniformes, `request_id` y log de acceso
- Hecho: cuerpo `{"error": {code, message, request_id}}` en todos los errores, una línea de log por petición, los 5xx
  no muestran la causa.
- Review (8): 6 corregidos, entre ellos inyección de líneas en el log y claves en los logs (ahora se ocultan);
  2 rechazados por ser trabajo de pasos posteriores.
- Error del agente: un test fallaba por el log de `httpx`, no por el código; de ahí arrancar uvicorn con
  `--no-access-log`.
- Verificación: 387 passed.

### 2026-11-29 — Cambio de protocolo
- Decisión del usuario: una rama y una PR por fase, un commit (o varios) por paso.

### 1.2 — `/health` y `/forecast`
- Hecho: *app factory* (importar no lee `.env`), servicios construidos al primer uso, mismas reglas de `origin` que el CLI.
- Review (5): corregido un 500 con años fuera de rango (ahora 422); pospuesto al 1.4 el 502 para orígenes fuera de la
  ventana de Open-Meteo.
- Error del agente: dijo que cargar el modelo costaba «unos ms»; medido, ~170 ms (resuelto con la caché del 2.1).
- Verificación: 408 passed; uvicorn real.

### 1.3a — `/forecast/latest`, `/history`, `/model`
- Decisión del usuario: guardar la explicación (tabla `forecasts`) en vez de llamar al LLM en cada vista.
- Review (8): 6 corregidos (predicciones y explicación en una sola transacción, desempate de `latest()`, `/model`
  500 → 503).
- Verificación: 455 passed; ~350 líneas, entregadas en dos commits.

### 1.3b — `POST /explain`
- Error de diseño del agente (visto en la review): `/explain` volvía a pedir el tiempo a Open-Meteo. Decisión del
  usuario: guardar el `ForecastSummary` con cada previsión y reutilizarlo (28 ms frente a 195 ms, sin red).
- Pospuesto al 6.4: sin token ni límite en los endpoints que gastan cuota de NVIDIA.
- Verificación: 493 passed.

### 1.4 — Timeouts → 504, `AI_MOCK_MODE`, ventana de Open-Meteo
- Comprobado antes de programar: la ventana real de Open-Meteo (−93 / +15 días) y que un *read timeout* llega como
  `ConnectionError`, no como `Timeout`.
- Hecho: 504 para timeouts, `AI_MOCK_MODE=ok|down|timeout`, 422 `origin_out_of_range` antes de llamar.
- Review (4, corregidos): un fallo de DNS o una conexión rechazada daban 504 en vez de 502 (en urllib3 2.8 son
  subclases de `ConnectTimeoutError`), entre otros.
- Verificación: 538 passed; demo de fallo con uvicorn real.

### 2.1 — `/metrics` y caché del modelo
- Hecho: error en vivo (MAE / RMSE / MAPE, por hora y frente al de test); caché de `model.joblib`, pedida por el
  usuario (`/model` de 168 ms a 2 ms).
- Review (3): 2 corregidos (MAE NaN → 500; orden de `model_versions`); rechazado un *hash* del modelo (solo `save` lo
  escribe, de forma atómica).
- Verificación: 574 passed; MAE en vivo 740 MW frente a 640 MW de test.

### 2.2 — `/pipeline/status`
- Hecho: `recent(kind, limit)` con tests de contrato SQL / *fake*; `GET /pipeline/status` con la última ejecución de
  cada tipo y las más recientes.
- Decisiones del usuario: `/explain` no se registra como ejecución; el campo `error` muestra solo el tipo de excepción
  (podía exponer rutas locales; el agente proponía dejarlo para el 6.4).
- Review (6): corregido el orden con empates de `started_at`; rechazados un índice y la lectura en una transacción;
  pospuesto al 2.3 una ejecución que se queda en `running`.
- Verificación: 619 passed; uvicorn contra `data/energy.db`.

### 2.3 — `/health` con comprobaciones
- Hecho: cuatro comprobaciones (`model`, `database`, `last_pipeline_run`, `ai_provider`), siempre 200, sin llamadas
  externas ni rutas en `detail`; `AIStatusRecorder` en memoria que envuelve al cliente de IA.
- Decisiones del usuario: `ai_provider` desde ese registro en el proceso (ve también los fallos de `/explain`);
  `degraded` si falla la última ejecución de algún tipo, si la más reciente tiene más de 36 h, si una lleva más de 2 h
  en `running` o si nunca se ejecutó.
- Review (9): 6 corregidos: `/health` creaba la carpeta y el fichero SQLite (ahora motor de solo lectura; vuelve la
  aserción original del test), un `DATABASE_URL` inválido daba 500, un modelo corrupto se describía como ausente, edad
  negativa, `app.py` creaba el registro en vez de `bootstrap` y un docstring desfasado. Rechazados: *timeout* de
  conexión (SQLite local, D2) y compartir el modelo entre servicios (~2 MB por copia).
- Verificación: 647 passed; uvicorn contra `data/energy.db` con `AI_MOCK_MODE=down`: `/explain` 502 → `ai_provider`
  `degraded`; `last_pipeline_run` `degraded` (última ejecución hace 100 h).

### 2.4 — Señal de deriva
- Hecho: regla pura `is_drift` (MAE en vivo > 1,5 × MAE de test); campo `drift` en `/metrics` y comprobación `drift`
  en `/health`.
- Decisiones del usuario: comprobación propia que cuenta para `degraded`; sin veredicto con menos de 24 horas
  verificadas; en `/metrics?days=N`, sobre la misma ventana; tras la review, solo cuentan las horas del modelo actual.
- Review (6): 5 corregidos, el principal: tras reentrenar, las horas del modelo anterior se comparaban con el MAE de
  test del nuevo y `/health` seguía pidiendo reentrenar hasta 7 días (el usuario eligió contar solo el modelo actual).
  También: un segundo fallo y una traza extra si la BD no se lee, detalle contradictorio con MAE de test 0 o redondeo
  a «1.50», ventana copiada en vez de importada. Rechazado: mover helpers de tests (es el patrón del repo).
- Verificación: 667 passed; uvicorn contra `data/energy.db`: 72 horas del modelo actual, ratio 1,16 → `drift: false`.

### 3.0 — Streamlit y su skill oficial
- Hecho: `streamlit>=1.68,<2` en `requirements.txt`; `httpx` pasa de dev a runtime (cliente del dashboard, 3.1);
  skill `developing-with-streamlit` copiada a `.claude/skills/` y nota en `AGENTS.md` (ignorar uv, Snowflake, `secrets.toml`).
- Decisiones del usuario: las tres versiones/opciones propuestas (cota de Streamlit, `httpx` frente a `requests`, copiar la skill).
- Error del agente: `streamlit skills --yes` no pudo crear enlaces simbólicos y la instaló global; se copió al repo y
  se borró la copia global para no duplicar el nombre.
- Verificación: `pip check` sin conflictos; 663 passed; la skill aparece en Claude Code.

### 3.1 — Cliente HTTP del dashboard
- Hecho: `ApiClient` con un método por endpoint, `X-Request-ID` y `User-Agent` propios en cada llamada, errores como
  `ApiError` / `ApiUnavailableError` con su `request_id`; tests contra la app real (`TestClient`) y `MockTransport`.
- Decisiones del usuario: devolver los contratos Pydantic de la API en vez de modelos propios o diccionarios.
- Review (8): 7 corregidos: redirección (`http://` en Render) parseada como cuerpo, excepciones de httpx sin envolver,
  un 404 ajeno a la API tomado por «sin previsión», `from energy_forecast import services` sin detectar, `API_URL`
  vacío, *datetimes* sin zona leídos como UTC, y CRLF en `requirements*.txt` del 3.0. Pospuesto a la fase 5: *timeout*
  de 10 s frente al arranque en frío de Render.
- Error del agente: un salto de línea escapado que el *heredoc* convertía en real, al editar tests (fallaban al
  importar, no en silencio); se corrigió con `Edit`.
- Verificación: 695 passed; cliente contra uvicorn con `data/energy.db` (el `request_id` del 422 aparece en el log).

### 3.2 — Vista de producto del dashboard
- Hecho: `app.py` con navegación y `app_pages/product.py` (tarjetas de pico/valle/energía frente a la semana
  anterior, dos gráficas ECharts, explicación con *badge* del proveedor, botones `POST /forecast` y `/explain`,
  explorador de `/history`); lógica pura en `shaping.py` / `charts.py`; tests unitarios y `AppTest` contra la app real.
- Decisiones del usuario: las dos gráficas, interfaz en inglés y horas siempre en Europe/Madrid.
- Skills: `developing-with-streamlit` (leída del repo: la sesión no la cargaba) y `dataviz`; los colores por defecto
  de Streamlit fallaban su validador (azul claro con contraste 1,79:1), se usa el par azul/naranja validado.
- Review (7): 6 corregidos: aviso «sin previsión» junto a un error de la API, etiquetas repetidas al atrasar la hora,
  «semana anterior» en UTC en vez de hora de Madrid, `API_URL` mal formado como traza, rango del histórico atado a la
  última previsión, mensaje con rango vacío. Rechazado tras comprobarlo con `AppTest`: el `date_input` con `key`
  conserva la selección cuando cambia su valor por defecto.
- Verificación: 727 passed; dashboard contra uvicorn con `data/energy.db` (agent API y captura en Edge *headless*).

### 3.3 — Vista de operación del dashboard
- Hecho: página *Operations* con `/health` (cinco comprobaciones con icono y texto), error en vivo y deriva
  (`/metrics`, MAE por hora frente al de test), ejecuciones del pipeline, ficha del modelo y llamadas fallidas de la
  sesión con su `request_id`; lógica pura en `ops.py`.
- Decisiones del usuario: `/forecast/latest` sigue siendo la última previsión guardada, no la de origen más reciente
  (el agente proponía cambiarlo al ver una previsión del 8 oct tras un *backfill*).
- Review (8): todos corregidos: un 503 ajeno a la API tomado por «sin modelo», aviso de reentrenar tras un fallo de
  red, motivo de «sin veredicto» de deriva, umbrales copiados en vez de importados de `domain.monitoring`, ratio de
  la ventana junto al veredicto del modelo actual sin aclararlo, `/model` repetido en cada recarga sin modelo,
  `best_model` ausente en las métricas, código HTTP como `502.0`.
- Verificación: 752 passed; con `AI_MOCK_MODE=down`, 502 en *Regenerate explanation* → *Operations* muestra
  `AI provider` en `Degraded` y el mismo `request_id` que el log de la API.

### 3.4 — Prueba de que el dashboard usa el backend real
- Hecho: campo `client=` en la línea de acceso de la API (primer token del `User-Agent`, solo caracteres seguros, si
  no `-`); sección en el README con el log real al abrir las dos vistas (`client=energy-forecast-dashboard/0.1.0`).
- Decisiones del usuario: registrar solo el primer token del `User-Agent` (no la cabecera entera ni nada); cambia la
  regla «nunca se registran cabeceras» de ARCHITECTURE §4.2, así que el agente lo preguntó antes de tocarla.
- Review (6): 4 corregidos: `API_URL` con puerto inválido aún daba una traza, un token con forma de secreto se
  habría registrado (ahora solo `producto/versión`), error silenciado al leer el último día con datos, comando de
  uvicorn sin `--no-access-log` en `AGENTS.md`. Rechazado: «una semana antes» en hora de Madrid (dashboard) frente a
  168 h (resumen de la IA) difiere solo en las semanas de cambio de hora; unificarlo tocaría el contrato del borde IA.
  El usuario decidió separar «sin previsión» de una ruta inexistente: nuevo código 404 `forecast_not_found` (contrato
  en ARCHITECTURE §4), que es lo único que el dashboard trata como «aún no hay previsión».
  Su review (4): 3 corregidos (el código en un solo sitio, test del mapeo, filas en la tabla de errores de
  ARCHITECTURE §4, que además estaba partida por un párrafo); rechazado: API antigua con dashboard nuevo, se despliegan
  juntos.
- Verificación: 760 passed (766 tras `forecast_not_found`); tests de la línea (incluidos intentos de falsificar
  campos) y del dashboard contra la app real.
- CI en rojo tras abrir el PR: `httpx2` 2.18 (el `TestClient` de Starlette) rechaza objetos `httpx.Timeout`; en
  local había 2.16. El agente lo reprodujo con las versiones de CI y pasó los *timeouts* a número/tupla.

### 4.1 — Bootstrap de datos y modelo desde un clon limpio
- Hecho: CLI `bootstrap_data` (`ingest` → `train` solo si no hay modelo, `--retrain`, `--input` ruta o URL); lo usan
  README, job de integración de CI y, en la fase 5, el build. Corregido: `DATASET_PATH=file://…` se trataba como ruta.
- Decisiones del usuario: CLI nueva y **sin forecast** (el build no depende de Open-Meteo); despliegue solo con
  Render nativo, Docker (5.5) queda como alternativa si Render falla.
- Review (7): 3 corregidos (`--input` relativo se resolvía desde la carpeta actual y no desde la raíz, como
  `DATASET_PATH`; aviso al conservar un modelo existente; exit 2 por configuración en el README). Rechazados: build sin
  `NVIDIA_API_KEY` (Render la pasa también al build), `file:/` con una barra, test separado de `ingest`+`train` (ya
  está en `tests/cli`). Pospuesto a 4.2: lógica de pasos duplicada con `pipeline`.
- Error del agente: el test del aviso usaba `caplog`, que no ve nada porque `setup_logging` cambia los *handlers*;
  ahora lee `--log-file`, como el resto de tests de CLI.
- Verificación: 782 passed; prueba real con el dataset completo vía `file://` en una carpeta temporal (ingest + train
  en 11 s, segunda ejecución solo ingest, URL inexistente → exit 2).

### 4.2 — `PipelineService`: la orquestación sale de los CLIs
- Hecho: `services/pipeline.py` (orden, política de entrenamiento, parada en el primer fallo relanzando el error
  original); `pipeline` y `bootstrap_data` quedan finos, con un único mapeo error → exit code (`cli/__init__.py`).
- Decisiones del usuario: `ModelStore.exists()` en vez de mirar la ruta desde el CLI; sustituir los tests que
  cambiaban `ingest/train/forecast.main` (ya no se llaman) por tests de comportamiento con los pasos reales, escritos
  **antes** del cambio y en verde antes y después, más tests del servicio.
- Review (6): 3 corregidos (fallo al escribir el informe → exit 1 con log y no traza; diagrama del README con el
  contrato antiguo; orden de imports). Aceptado y documentado: el exit code depende del tipo de error y no del paso
  (p. ej. `ValidationError` al entrenar pasa de 1 a 2). Rechazado: crear el cliente de IA sin usarlo en el build (no
  hace red). Pospuesto a 4.3: un *engine* nuevo por llamada a `build_pipeline_service`.
- Error del agente: dos tests de ejecución real «pasaban» sin comprobar nada tras el cambio (parcheaban `train.main`,
  que ya no se llama); el agente lo vio y ahora comprueban el log y la salida.
- Verificación: 792 passed; prueba real en carpeta temporal: `bootstrap_data` conserva el modelo y `pipeline`
  predice con Open-Meteo real.

### 4.3 — Ejecución programada: `POST /pipeline/run` + GitHub Actions
- Hecho: endpoint con `Bearer PIPELINE_TOKEN` (tiempo constante), una ejecución a la vez (409), `PipelineService`
  construido una vez por app; `daily-pipeline.yml` (05:00 UTC + manual, se salta sin `PROD_URL`) →
  `scripts/trigger_pipeline.sh` (despierta con `/health`, un solo POST). Nuevo mapeo `DataLoadError` → 502.
- Decisiones del usuario: **síncrono** (200 con el resumen; el job sale en rojo si falla) frente al 202 en segundo
  plano del plan, tras pedir más explicación; sin token configurado → 503 `pipeline_run_disabled`.
- Review (7): 4 corregidos (presupuesto de tiempos del script dentro del `timeout-minutes`, token con espacios o
  salto de línea, `PROD_URL` pasado por `env` y no interpolado en el shell, token por stdin y no en los argumentos de
  `curl`). Rechazados: 503 antes del 401 (decisión del usuario), «segundos» (medido: 2,2 s; 8,7 s reentrenando).
  Pospuesto a 6.4: bloqueos de escritura de SQLite durante la ingesta (1,6 s medidos, por debajo de la espera de 5 s).
- Error del agente: `TrainPolicy` en `services/` hacía que `api/schemas.py` (que importa el dashboard) arrastrara la
  capa de servicios; se movió a `domain/models.py`. El `run:` del workflow era YAML inválido (`": "` dentro del JSON);
  lo marcó el IDE y se pasó a bloque `|`.
- Verificación: 812 passed; API real con `uvicorn` y el dataset completo, vía el script del workflow: 200, 401
  (exit 22), 409 con dos llamadas a la vez, ejecuciones visibles en `/pipeline/status`, token ausente del log.

### 4.4 — Cuarentena de filas rechazadas
- Hecho: tabla `rejected_observations` (fila original en JSON, motivo, `run_id`, posición en el origen), guardada antes
  del *upsert*; `rows_rejected` por ejecución en `/pipeline/status`; reprocesar = volver a ingerir (documentado).
- Decisiones del usuario: la tabla solo crece (cada ingesta guarda sus rechazos); recuento por ejecución en
  `PipelineRun` en vez de un total único.
- Review (5): 4 corregidos (`to_json` redondeaba a 10 decimales, `row_index` dependía del índice del origen, «línea del
  CSV = `row_index` + 2» falso con líneas en blanco, `raw` no es el texto del fichero). Rechazado: borrar la cuarentena
  de una ingesta que falla después de validar (esas filas sí se rechazaron; coherente con la decisión de solo añadir).
- Verificación: 833 passed; CSV real (0 rechazos) con 4 filas corrompidas a mano, dos ingestas sobre una copia de la BD
  anterior al paso: tabla creada sin migración, 4 filas por ejecución, `rows_rejected: 4` en la API real.

### 5.0 — Plugin de Render
- Decisiones del usuario: instalar el plugin oficial de Render (v0.2.2, revisado por el partner) para validar
  `render.yaml` y leer los logs de build/deploy; lo instala el usuario (OAuth a su cuenta) y puede revocarlo al acabar.
- Hecho: el agente solo recomendó y registró la decisión; no tiene la CLI `claude` en el PATH ni puede hacer el OAuth.

### D2 — CSV del dataset publicado en una release de dsia-dataset
- Hecho: workflow `update-dataset.yml` en dsia-dataset (04:00 UTC + manual): restaura `data/raw/` de la caché de
  Actions, baja el CSV anterior de la release, `build_dataset --update` y sube CSV + informe a `dataset-latest`; sin commits.
- Decisiones del usuario: release fija frente a commitear el CSV (D2); el usuario creó la release e hizo commit y push.
- Error del agente: el `run:` con `": "` era YAML inválido (como en 4.3), se pasó a bloque `|`; el comando de la release
  se dio con continuaciones `\` de bash y el usuario usa PowerShell (falló sin dejar restos; se repitió en una línea).
- Verificación: `ingest` desde la URL de la release en una BD temporal: 69 568 filas, 0 rechazadas.

### 5.1 — Comandos de arranque en producción
- Hecho: sin cambios de código (la configuración ya sale del entorno y `PORT` es solo un argumento); comandos de
  producción en README, AGENTS y ARCHITECTURE.
- Review (0): diff solo de documentación, sin hallazgos.
- Error del agente: el primer ensayo usó `PORT=10000 cmd --port $PORT`, que expande `$PORT` antes de asignarlo
  (fallo del ensayo, no de la app); se repitió con `export PORT`, como hace Render.
- Verificación: 829 passed; ensayo en un clon limpio con Python 3.12, solo `requirements.txt` y sin `.env`:
  `bootstrap_data` desde la URL del dataset (~20 s), `/health` ok, `POST /forecast` 200, `/pipeline/run` 503 sin token
  y las dos vistas del dashboard sin errores contra esa API (líneas `client=energy-forecast-dashboard` en su log).

### 5.2 — `.env.example` completo
- Hecho: lista todas las variables agrupadas por quién las lee (API/CLIs, dashboard, Render/scripts, GitHub); faltaba
  `API_URL`, que el dashboard solo lee del entorno (no de `.env`). `DATASET_PATH` apunta a la release de D2.
- Tests primero: todo campo de `Settings` y `API_URL` aparece en el fichero (falló por `API_URL`) y el fichero carga
  como configuración mock válida; `clean_env` sale ahora de `Settings` (no limpiaba `AI_MOCK_MODE`).
- Review (0): sin hallazgos.
- Verificación: 831 passed; clon limpio sin `.env` ni variables y sin BD ni modelo: API y dashboard arrancan,
  `/health` `degraded` explicando qué falta, `/model` 503.

### 5.3 — Smoke test del despliegue
- Hecho: `scripts/smoke_test.py` (solo stdlib): espera a `/health`, `model` + `database` en `ok`, contrato de
  `POST /forecast`, `/metrics`; `request_id` en cada línea, exit 0/1/2. Workflow manual `smoke.yml` contra `PROD_URL`.
- Decisiones del usuario: Python en vez de bash (el plan decía `.sh`); `POST /forecast` en vez de `GET /forecast/latest`;
  solo `model` y `database` hacen fallar, el resto avisa.
- Review (9): 8 corregidos (redirección `http`→`https` convertía el POST en GET, `IncompleteRead` no capturado,
  espera de 90 s frente a ~5 min de `trigger_pipeline.sh`, espera más allá del plazo, input sin tipo, sin `concurrency`
  con el pipeline diario, `true` aceptado como MAE, inglés en ARCHITECTURE). Rechazado: mover fixtures compartidas de
  los tests (los del dashboard ya las importan así; refactor aparte).
- Verificación: 851 passed (20 nuevos, primero en rojo); ejecución real contra la API del clon limpio: `Smoke OK` con
  un reintento real al arrancar, `FAIL wake` con la API parada, exit 2 con una URL sin esquema. El run en Actions, en 5.4.

### 5.4 — Despliegue en Render (Blueprint)
- Hecho: `render.yaml` con la API y el dashboard (frankfurt, plan gratuito); el agente creó el Blueprint y siguió los
  deploys con el MCP de Render; las claves las metió el usuario en el dashboard de Render, nunca en el chat.
- Decisiones del usuario: región frankfurt, proveedor nvidia, `PIPELINE_TOKEN` generado por Render; desplegar primero
  con SQLite y pasar luego a Neon (5.4b).
- Fallos encontrados al desplegar (con test): el error de configuración imprimía parte del `PIPELINE_TOKEN` en el log
  del build (`hide_input_in_errors`); un 429 de Open-Meteo con `Retry-After` dejaba `POST /forecast` colgado (ahora
  falla al momento).
- Verificación: smoke OK en la URL pública; `daily-pipeline` lanzado a mano desde Actions: verde y visible en
  `/pipeline/status` (ingest + forecast).

### 5.4b — Base de datos persistente (Neon)
- Hecho: `DATABASE_URL` a Postgres en Neon (psycopg 3, `pool_pre_ping`, pool acotado); los tests de contrato de los
  repositorios corren también contra un Postgres real (opt-in local, job `postgres` en CI).
- Decisiones del usuario: Neon frente a Render Postgres (caduca a los 30 días); `psycopg[binary]` aprobado; la cadena
  de conexión la pegó el usuario en Render (el agente no la leyó).
- Review (8): 7 corregidos (alias `postgres+driver`, pool y espera de 10 s, guarda `_test` antes de borrar tablas,
  imports, finales de línea); rechazado: ampliar el job `postgres` a toda la suite (solo los repositorios tocan SQL).
- Error del agente: lanzó el smoke antes de que el deploy nuevo estuviera live; despertó la instancia antigua
  (SQLite) y dio OK. Se vio por la versión del modelo y se redesplegó.
- Verificación: 865 passed (287 contra Postgres); en Render, el forecast sigue tras reiniciar el servicio.

### 5.5 — Empaquetado Docker (alternativa local)
- Hecho: `Dockerfile` (Python 3.12, usuario no root), `.dockerignore` y `docker-compose.yml` con `bootstrap` → API →
  dashboard y los mismos comandos de arranque que en Render (un test lo comprueba contra `render.yaml`).
- Decisiones del usuario: servicio `bootstrap` de una vez, SQLite en volúmenes, `.env` opcional leído al arrancar.
- Review (5): corregidos todos: reentrenar en cada `up` (un modelo viejo sobrevivía a un cambio de código), arrancar
  sin red si ya hay modelo, fijar `MODEL_PATH`/`REPORTS_DIR` frente a `.env`, construir la imagen una sola vez y
  documentar Compose 2.24+.
- Verificación: 8 tests nuevos (primero en rojo); `docker compose up` desde cero: `Smoke OK`, las dos vistas del
  dashboard sin errores contra la API del compose, la previsión sigue tras `down` + `up` y, con el CSV inaccesible,
  la API arranca con el modelo del volumen.

### 5.6 — Release candidate y ensayo de rollback
- Hecho: versión `0.9.0rc1` (tag `v0.9.0-rc1`) visible en `/health`; sección "Despliegue" del README con URL, build,
  variables, arranque, smoke, publicación y rollback; `smoke_test.py --expect-version` para no validar el deploy viejo.
- Decisiones del usuario: creó y subió el tag; hizo el rollback y reactivó el auto-deploy desde el dashboard de Render.
- Review (7): 6 corregidos (`--expect-version`, regla del tag con `-rcN`, test atado a la fila *Versión*, mensaje claro
  si falta la sección, rollback del dashboard, comentario de versión genérico). Rechazado: "las variables no vuelven
  atrás" (la documentación de Render dice que sí).
- Verificación: 879 passed; ensayo real: rollback en 51 s sin build (`0.1.0` en `/health`), vuelta a `0.9.0rc1` con
  *Deploy latest commit* (reactivar el auto-deploy no desplegaba, al contrario que la documentación); el
  `POST /forecast` falló por la cuota diaria de Open-Meteo agotada en la IP compartida de Render.

### 6.0 — Solo previsiones guardadas (cuota de Open-Meteo)
- Hecho: el dashboard ya no lanza previsiones (queda "Regenerate explanation"); el smoke test lee
  `GET /forecast/latest`; `daily-pipeline` se reintenta a las 08:00 UTC si ese día no hay previsión correcta
  (`scripts/forecast_ran_today.py`); el bootstrap de Docker guarda una previsión.
- Decisiones del usuario: propuso quitar la predicción manual; aceptó el smoke de solo lectura (deshace su elección de
  5.3) y el reintento.
- Review (6): corregidos todos: el reintento mira todas las previsiones del día (un fallo posterior no anula la de las
  05:00), aviso si la previsión guardada tiene más de 2 días, textos del dashboard y de `smoke.yml`, y la llamada de
  pago del bootstrap de Docker documentada.
- Verificación: 895 passed; `Smoke OK` contra Render con la cuota de Open-Meteo agotada (antes fallaba); compose desde
  cero con previsión guardada y solo el botón de explicación.

### 6.0b — Tiempo de respaldo si Open-Meteo falla
- Hecho: si Open-Meteo falla (cuota, caída, *timeout*), la previsión usa el tiempo observado una semana antes y lo marca
  con `weather_source: "fallback"` (tabla nueva `forecast_weather_sources`); lo dicen la explicación y un aviso naranja
  del dashboard, y el reintento de las 08:00 lo repite.
- Decisiones del usuario: propuso el respaldo y poder repetir la previsión desde su IP; eligió hacerlo en dos pasos
  (6.0b + 6.0c), con el campo nuevo `weather_source` en la respuesta.
- Review (5): corregidos el reintento frente a una API sin `weather_source` (despliegue a medias) y textos del README y
  del workflow; rechazados mirar la previsión del día en vez de la última (la última es la que se ve) y una respuesta
  incompleta de Open-Meteo sin respaldo (el cliente ya la convierte en `ExternalServiceError`).
- Verificación: 920 passed (y la suite completa con integración); los tests antiguos de 502 / código 1 siguen, sin
  tiempo de respaldo.

### 6.0c — Previsión con el tiempo pedido desde otra IP
- Hecho: `POST /pipeline/run` acepta `weather` (24–168 horas, con token) y la previsión lo usa sin llamar a Open-Meteo
  (`weather_source: "provided"`); el CLI `forecast_from_here` lo pide desde la IP de quien lo ejecuta y lo envía.
- Decisiones del usuario: propuso pedir el tiempo desde su IP para sustituir la previsión de respaldo; aprobó el campo
  `weather` en la petición (como parte de 6.0b + 6.0c).
- Review (5): corregidos todos: ventana de tiempo que cubre el origen aunque la ingesta lo adelante, mensaje (no traza)
  si Open-Meteo no sirve esas horas, horas repetidas rechazadas antes de ingerir, cliente creado en `bootstrap.py` y
  `provided` explicado en el *prompt*.
- Error del agente: lanzó sin `-m "not integration"` un test que llama a NVIDIA de verdad (falló una vez por respuesta
  cortada, pasó al repetirlo).
- Verificación: 958 passed (suite completa); ejecución real contra una API local desechable: tiempo de Open-Meteo
  desde esta IP, previsión guardada con `provided` y el token fuera de los logs.

### 6.1 — Diagrama del sistema (requisito obligatorio)
- Hecho: §1 de `ARCHITECTURE.md` reescrita según el PDF: diagrama Mermaid (fuentes → Bronze → validación y
  cuarentena → Silver → Gold → motor → API/dashboard → usuario; orquestador y monitorización discontinuos), tabla por
  componente, flujos de datos, control y negocio, y ETL frente a ELT; imagen en `docs/` y test que la protege.
- Decisiones del usuario: exportar con mermaid-cli por `npx` (sin dependencia nueva en el repo; comando en §1.1).
- Review (7): corregidos todos: la capa Raw no es inmutable (`dataset-latest` se sustituye cada día; el riesgo pasa a
  6.4), el orquestador llega a los pasos por `POST /pipeline/run`, motor también por petición, reintento con
  `provided`, test de flechas discontinuas más estricto, comentarios de `smoke.yml` y un solo comando de exportación.
- Verificación: 958 passed; el diagrama renderiza (revisado en imagen; la versión horizontal era ilegible y se pasó
  a vertical).

### 6.2 — README para alguien de fuera
- Hecho: cabecera con las URL desplegadas y el flujo del sistema, inicio rápido, valor de negocio (la decisión que
  apoya y su error), tabla de la API, tests y CI al día y "Mejoras posibles"; el resto (datos, modelo, IA, despliegue,
  limitaciones) se conserva.
- Decisiones del usuario: presentar el valor como operación del día en curso (no puja en el mercado diario), tras
  comprobar que la ejecución de las 05:00 cubre las 24 h siguientes a la última hora publicada; ~48 h, como mejora.
- Review (5): corregidos el valor de negocio (lo anterior), el reintento de las 08:00 ante una previsión antigua lanzada
  hoy, respuestas de Open-Meteo ilegibles (ahora van al tiempo de respaldo, no a un 500) y `forecast_from_here` con
  datos de más de 5 días (para antes de ingerir); `ApiClient.forecast` se queda (lo usan los tests), con nota.
- Error del agente: el primer borrador afirmaba que `requirements-dev.txt` trae `httpx` y que se testea la
  concurrencia de los workflows, y repetía sin comprobarlo que la previsión sirve para el mercado diario.
- Verificación: clon limpio desde GitHub con Python 3.12 siguiendo solo el README: `bootstrap_data` en 17 s,
  `forecast`, `Smoke OK` contra su API y el dashboard renderizado sin errores contra ella.

### 6.3 — RELEASE.md
- Hecho: `RELEASE.md` con versión, contenido y problemas conocidos, enlazado desde el README; test de enlaces y anclas.
- Problema conocido nuevo: el día siguiente a un festivo (9-12-2026, MAE real 2.789 MW, 4,4 veces el de test),
  medido con `/history`; en README como limitación y como mejora (festivo en los retardos).
- Decisiones del usuario: sin guion de demo, plan B ni ensayo, porque la presentación ya se hizo (2-12-2026).
- Error del agente: escribió el guion y las capturas sin preguntar si la presentación seguía pendiente; el subagente
  de review mostró las líneas no secretas de `.env` (filtró claves y tokens), algo que AGENTS.md prohíbe.

### 6.4 — Revisión de riesgos
- Hecho: límite común de 6 llamadas/min a `POST /forecast` y `/explain` (429 `rate_limited`); `max_tokens` 400;
  huella del CSV en el log de cada ingesta; SQLite documentado en RELEASE. Cobertura 98,9 %.
- Decisiones del usuario: límite de llamadas en vez de token; 400 *tokens* con una prueba real de pago; SQLite
  solo documentado (producción usa Postgres).
- Review (9 + 7): corregidos filas fuera de la hora en punto, URL SQLite en memoria, `LOG_LEVEL` (minúsculas,
  WARN/FATAL), origen del CLI en UTC y respuestas de NVIDIA mal formadas; rechazados 4 hallazgos que describían el
  árbol antiguo y el bloqueo global del límite (decisión del usuario). `/security-review` no arrancó (sin
  `origin/HEAD`): revisión manual de endpoints, token, SQL y logs, sin hallazgos nuevos.
- Error del agente: lanzó una vez el test de pago de NVIDIA sin `-m "not integration"`; los subagentes de review
  volvieron a leer `.env` (la línea `LOG_LEVEL`).
- Verificación: 987 passed; integración 3 passed; test real de NVIDIA en verde con 400 *tokens*.

### 6.5 — AI_USAGE final
- Hecho: resumen de herramientas, flujo agéntico (contexto, permisos, hook, ramas, decisiones, review) y aceptado /
  rechazado al principio del fichero; límites de la IA del sistema al día con el 6.4.
- Lección anotada: el `deny` de `Read(./.env)` no cubre la shell.
- Review (0): sin hallazgos; cada afirmación del resumen contrastada con las entradas por paso.
- Verificación: 987 passed.

### 6.6 — Versión 1.0.0
- Hecho: `__version__`, fila *Versión* del README y RELEASE en `1.0.0`; texto de la PR de la fase 6.
- Decisiones del usuario: merge, tag `v1.0.0` y push, que hace el usuario; el agente comprueba el despliegue.
