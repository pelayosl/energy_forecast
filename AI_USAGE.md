# Uso de IA

En este documento se recogen las herramientas de inteligencia artificial generativa empleadas en este sistema.

## IA dentro del sistema

| Campo | Valor |
|---|---|
| Proveedor | **NVIDIA API Catalog** (`https://integrate.api.nvidia.com/v1`), llamado con `huggingface_hub.InferenceClient(base_url=...)` |
| Tarea | `chat_completion` |
| Modelo | `nvidia/nemotron-3.5-super-vl-120b-a12b` (configurable con `NVIDIA_MODEL`) |
| Para qué | Explicar en lenguaje natural la previsión de 24 h a partir de un resumen numérico (`ForecastSummary`) calculado por el dominio. El LLM solo redacta, no calcula cifras ni sustituye al modelo sklearn |
| Modo en tests y CI | `mock` (`AI_PROVIDER=mock`, sin `NVIDIA_API_KEY`): plantilla determinista, sin red |
| Si el proveedor falla | La previsión no falla, se usa la explicación del mock |

**Por qué no un modelo del Hub de Hugging Face.** El modelo del curso (`mistralai/Mistral-7B-Instruct-v0.3`) no tenía
ningún proveedor de inferencia activo en Hugging Face (noviembre de 2026) y las cuentas gratuitas ya no incluyen
créditos para Inference Providers. NVIDIA API Catalog es gratuito para prototipos, es compatible con la API de OpenAI y permite usar el mismo `InferenceClient` del curso.

**Qué se ajustó tras probarlo con llamadas reales:**

- Nemotron es un modelo con razonamiento. Con el razonamiento activo gastó 196 de los 200 tokens razonando y la
  respuesta salió cortada (`finish_reason=length`), así que se desactiva (`enable_thinking=False`). Sin él responde
  en 1-1,5 s.
- Una respuesta vacía o cortada se trata como fallo del proveedor y activa el *fallback* al mock.
- Se eliminan los posibles bloques `<think>...</think>` de la respuesta, por si el razonamiento se reactiva.

Condiciones de uso: gratuito con el NVIDIA Developer Program solo para prototipos, investigación y pruebas, con límite
de peticiones por minuto. La clave (`NVIDIA_API_KEY`) solo vive en el `.env`, que está en `.gitignore`.

## IA como asistente de desarrollo

Se han empleado asistentes de código para el desarrollo del proyecto ii, aunque en absoluto con la profundidad y
exhaustividad que se utilizarán en el proyecto iii. Para este proyecto, se ha utilizado con el fin de optimizar algunos
procesos, ayuda con librerías y funciones que desconocía previamente, para supervisar el cumplimiento de la arquitectura
en capas, ayuda en la implementación de tests, y para documentación del código y la elaboración del README.

Criterio general: ninguna salida de la IA se aceptó sin revisarla y ejecutar los tests.

## Proyecto III — registro por tarea

El Proyecto III se desarrolla con un agente de código (Claude Code) siguiendo el protocolo de
[`DEVELOPMENT_PLAN.md`](DEVELOPMENT_PLAN.md) §6: una rama y una PR por fase (hasta el paso 1.1, una por paso), un commit o varios por paso, tests primero, revisión del diff y
una entrada aquí por paso, incluidas las sugerencias rechazadas. El contexto del agente está en
[`AGENTS.md`](AGENTS.md) / [`CLAUDE.md`](CLAUDE.md) y su configuración en `.claude/`.

### 2026-11-23 — Preparación: base del proyecto, análisis y plan

- **Herramienta y modelo:** Claude Code (app de escritorio) · `claude-opus-5-5`.
- **Objetivo:** copiar el Proyecto II como base de un repositorio propio, analizar qué pide el Proyecto III y escribir
  el plan de desarrollo.
- **Proceso:** copia sin `.venv` ni cachés y comprobación con `diff`; venv nuevo y `pytest` (350 passed); lectura
  del enunciado, de los temas 4 y 5 y del PDF de requisitos del diagrama; análisis de huecos frente al código;
  borrador del plan con decisiones D1–D7, que el usuario aceptó.
- **Aceptado:** copiar la muestra de un año a `data/` para que los tests no dependan de una ruta fuera del repo;
  corregir la ruta relativa de `DATASET_PATH`; el plan por fases.
- **Rechazado / corregido:** la ruta `../../dsia-dataset` heredada del Proyecto II (apuntaba fuera del workspace en
  la nueva ubicación).
- **Verificación:** `pytest -q` → 350 passed, 3 skipped (tests de la API pendientes).

### 2026-11-23 — Selección de skills y herramientas del agente

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5` (búsqueda web y lectura de la documentación oficial).
- **Objetivo:** elegir skills que mejoren el código generado (FastAPI, Streamlit, despliegue, revisión).
- **Aceptado:** skill oficial de FastAPI (incluida en el paquete instalado), skills oficiales de Streamlit
  (`streamlit skills`), plugin de Render (decisión en el paso 5.0), `gh` y las skills integradas `/code-review`,
  `/security-review`, `run`, `dataviz`, `update-config` y `skill-creator`. Tabla en `DEVELOPMENT_PLAN.md` §6.1.
- **Rechazado:** skills comunitarias de FastAPI/Streamlit (las oficiales siguen la versión instalada), plugins de
  revisión comunitarios y CodeRabbit (duplican `/code-review`; CodeRabbit envía el código a un tercero), el plugin
  Data (orientado a data warehouses) y el plugin MCP de GitHub (basta con `gh`). De la skill de FastAPI se descartan
  sus consejos sobre FastAPI Cloud, el CLI `fastapi`, uv y OpenTelemetry, que chocan con D2/D4.

### 2026-11-23 — Paso 0.2: contexto del agente, permisos, hook y skills del proyecto

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5` · skills `update-config` y `skill-creator`.
- **Objetivo:** que cualquier sesión del agente arranque con el contexto, las reglas y el protocolo del proyecto.
- **Aceptado:** `AGENTS.md` como fuente única (con `CLAUDE.md` importándolo); `.claude/settings.json` con comandos de
  solo lectura y `pytest` permitidos y lectura/edición de `.env` denegada; hook que ejecuta la suite rápida tras
  editar un `.py`; skills `step-start` y `step-finish` que codifican el protocolo.
- **Rechazado / ajustado:** el hook con `jq` que propone la plantilla (no está instalado en Windows): se escribió en
  Python con la librería estándar. Un hook síncrono: la suite tarda ~31 s, así que corre en segundo plano
  (`asyncRewake`) y solo avisa si falla. Las evaluaciones automáticas de `skill-creator`: las skills describen un
  procedimiento fijo y se validan usándolas en cada paso.
- **Verificación:** prueba del hook con un payload simulado (`.py` → suite en verde, `.md` → no hace nada);
  `settings.json` validado como JSON. `/code-review` encontró que la regla `Bash(git branch*)` aprobaba también
  `git branch -D`; se sustituyó por las formas de solo lectura. El `grep` de claves `nvapi-` daba falsos positivos con
  los valores de prueba y se acotó a claves de longitud real.
- **Cambio de protocolo pedido por el usuario:** el agente no hace commits, push ni PR; deja los cambios sin preparar
  y entrega un plan de commits que el usuario ejecuta (recogido en `AGENTS.md`, el plan §6 y `step-finish`).

### 2026-11-23 — Pasos 0.3, 0.5 y 0.4: limpieza, dependencias acotadas y CI

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5`.
- **Objetivo:** dejar el repositorio independiente del Proyecto II, con dependencias reproducibles y CI propio.
- **Aceptado:** rutas `proyecto_ii/` sustituidas en README, ARCHITECTURE y `scripts/run_pipeline.sh`;
  `requirements.txt` (ejecución) con versiones acotadas desde la versión probada hasta la siguiente mayor y
  `requirements-dev.txt` (tests; `httpx` pasa aquí porque solo lo usa `TestClient`); `.python-version` = 3.12;
  `urllib3` declarado porque `weather_client.py` lo importa directamente; workflow con dos jobs (tests con umbral de
  cobertura del 80 % e integración sobre la muestra versionada).
- **Rechazado / pospuesto:** añadir `ruff` al CI (dependencia nueva: pendiente de aprobación del usuario); ejecutar en
  CI los tests de integración con llamadas reales a Open-Meteo y NVIDIA (necesitan red y clave); quitar las marcas
  "(P. III)" de ARCHITECTURE y los `TODO (P. III)` del código (señalan trabajo pendiente; se resuelven en cada paso).
- **Verificación:** venv limpio con Python 3.12.14 → `pip check` sin conflictos, `pytest -q` 350 passed / 3 skipped;
  comandos de ambos jobs del CI ejecutados en local (cobertura 95,5 %; integración 2 passed); YAML validado.

### 2026-11-27 — Paso 1.0: skill oficial de FastAPI

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5` · skills `step-start` y `step-finish`.
- **Objetivo:** que el agente escriba la API (pasos 1.1–1.4) con las convenciones de la versión instalada de FastAPI
  (0.165.0) en vez de patrones antiguos de memoria.
- **Prompts / proceso:** instalación con `uvx library-skills install --skill fastapi --yes --claude`; lectura completa
  de la skill y contraste con las decisiones del plan (D2, D4) y las reglas de `AGENTS.md`.
- **Aceptado:** la skill copiada en `.claude/skills/fastapi/` (versionada con el repo). Se seguirán sus reglas de
  `Annotated` en parámetros y dependencias, tipos de retorno frente a `response_model`, routers con
  `prefix`/`tags` propios, endpoints `def` (no `async`) porque los servicios y SQLite son bloqueantes, sin `...` en
  modelos Pydantic y `max_body_size` para limitar el cuerpo de las peticiones.
- **Rechazado / ajustado:** la instalación por enlace simbólico (por defecto) falló en Windows sin modo desarrollador
  (`WinError 1314`) y, además, el enlace apuntaría a `.venv/`, que no se versiona: se usó `--copy`. La copia
  duplicada que la herramienta crea en `.agents/skills/` se borró (solo usamos Claude Code). De la skill se ignoran
  FastAPI Cloud, la CLI `fastapi dev/run`, `uv` y OpenTelemetry (usamos Render, `uvicorn`, pip y `logging`, como
  recoge `AGENTS.md`), y también SQLModel y Asyncer: el repo ya tiene repositorios sobre `sqlite3` detrás de
  `Protocol`s y añadir dependencias requiere aprobación.
- **Verificación:** `.claude/skills/fastapi/` con `SKILL.md` + 8 referencias; sin cambios de código ni de
  dependencias; suite rápida en verde (ver abajo); `/fastapi` disponible al abrir una sesión nueva de Claude Code.
- **PR:** _(la completa el usuario)_

### 2026-11-27 — Paso 1.1: contrato de errores, `request_id` y log de acceso de la API

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5` · skills `step-start`, `fastapi`, `code-review`.
- **Objetivo:** que todos los errores de la API tengan el mismo cuerpo `{"error": {"code", "message", "request_id"}}`
  con el código HTTP correcto, y que cada petición deje una línea de log trazable sin exponer secretos.
- **Prompts / proceso:** explicar → plan (el usuario pidió justificar los cambios de contrato antes de aprobarlo) →
  tests primero (`tests/api/test_errors.py`, fallando por `ModuleNotFoundError`) → implementación → review.
- **Aceptado:** `api/errors.py` (tabla excepción de dominio → HTTP/`code`, `AppError` para errores propios de la API,
  manejadores de validación y de `HTTPException` con el mismo cuerpo); `api/middleware.py` ASGI puro (reutiliza un
  `X-Request-ID` seguro o genera uno, una línea `event=request …` por petición, construye él mismo el 500 para que lleve
  `request_id` y línea de log); `ExternalTimeoutError` como subclase de `ExternalServiceError`; `setup_logging(stream=)`
  para que la API escriba en stdout; `create_app(settings)`; `__version__`. En los 5xx el cliente recibe un texto fijo y
  la causa va al log.
- **Cambios al plan aceptados por el usuario:** quitar el `skip` de `tests/api/test_api.py` pasa al 1.2 (prueba rutas
  del 1.2); un `ValueError` del servicio queda como 500 (también lo lanzan errores internos) y la entrada se validará en
  el esquema de la petición.
- **`/code-review` (8 hallazgos):** corregidos 6 — inyección de líneas de log por la ruta (`%0A` decodificado; ahora se
  re-codifica), mensajes de proveedor con posibles credenciales en el log (formateador que oculta `nvapi-…`, `Bearer …`,
  `api_key=`/`token=`…, también en trazas), `HTTPException` 5xx que mostraba su detalle, `status=500` falso cuando el
  cliente corta (`status=-`), `detail` no textual mostrado como `repr` y comentarios en español en código.
  **Rechazados / pospuestos:** «el 504 nunca ocurre porque nadie lanza `ExternalTimeoutError`» (cierto, pero es el
  paso 1.4 del plan; ARCHITECTURE lo indica); «faltan 500/504 en `responses` de `/forecast`» (la ruta se implementa en
  el 1.2); aplicar el texto fijo también a `AppError` 5xx (sus mensajes se escriben para el cliente por definición).
- **Errores del agente:** un test de «sin secretos en el log» fallaba porque el logger del propio cliente de test
  (`httpx`) registra la URL completa; el test se acotó a los loggers de la app (el fallo era del test, no del código).
  De ahí salió una tarea real: el access log de uvicorn incluye la *query string*, así que se arrancará con
  `--no-access-log` (anotado en ARCHITECTURE para el 5.1). Dos ediciones por *heredoc* corrompieron escapes (`\1`,
  `\n`); se detectaron con los tests y se corrigieron.
- **Verificación:** `pytest -q` 387 passed / 3 skipped; suite rápida con cobertura 96,6 % (`api/errors.py` 100 %);
  ~260 líneas cambiadas sin contar tests; `grep` de secretos solo con valores falsos de tests; sin dependencias nuevas.
- **PR:** _(la completa el usuario)_

### 2026-11-29 — Cambio de protocolo: una rama y una PR por fase

- **Decisión del usuario:** al ser un único desarrollador, las PR por paso solo añadían esperas para fusionar. Desde el
  paso 1.2 hay una rama por fase (`phase1/api-core`) y una PR al final de la fase; cada paso sigue cerrándose con sus
  comprobaciones, su entrada aquí y su plan de commits, así que el historial conserva una unidad revisable por paso.
- **Cambiado:** `DEVELOPMENT_PLAN.md` §6, skills `step-start` / `step-finish` y la memoria del agente.

### 2026-11-29 — Paso 1.2: `/health`, `/forecast` y dependencias

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5` · skills `step-start`, `fastapi`, `code-review`.
- **Objetivo:** exponer la previsión por HTTP con el mismo `ForecastService` que el CLI y la configuración validada al
  arrancar.
- **Prompts / proceso:** plan → el usuario pidió justificar los cambios de contrato y de diseño antes de aprobarlo →
  tests primero (17 de 18 fallaban con 404) → implementación → prueba real con uvicorn → review.
- **Aceptado:** `ForecastRequest` con las reglas del CLI (sin zona = UTC, en punto en UTC, campos desconocidos → 422,
  cuerpo opcional); `HealthResponse` con `version`; ajustes en `app.state` y servicio construido con `bootstrap` la
  primera vez que se usa (con *lock*), en lugar del `lru_cache` de módulo que decía el plan, para que los `Settings` de
  `create_app` sean los únicos y crear la app no abra `data/energy.db`; arranque con
  `uvicorn energy_forecast.api.app:create_app --factory --no-access-log` en lugar de `app = create_app()` a nivel de
  módulo, para que importar el módulo (los tests) no lea `.env` ni configure logs. Plan (1.2 y 5.1) y README
  actualizados. Rutas `def` (servicio y SQLite bloqueantes) y tipos de retorno en vez de `response_model`, según la
  skill de FastAPI; `responses` documenta 422/500/502/503/504 con `ErrorResponse`.
- **`/code-review` (5 hallazgos):** corregidos 2 — un `origin` fuera del rango de pandas (año 3000) o que desborda al
  pasar a UTC (año 1) daba 500; ahora 422 (años 2000–2100) — y un docstring en español. **Pospuesto al 1.4:** el
  servicio pide el tiempo a Open-Meteo antes de comprobar el histórico, y un origen anterior a la ventana de Open-Meteo
  (~3 meses) da 502 en vez de 422 (anotado en la fila 1.4 del plan). **Rechazados:** «el 504 documentado nunca
  ocurre» (lo hace el 1.4, como en el 1.1); «si construir el servicio falla, se reintenta en cada petición sin log»
  (reintentar es lo deseable si la BD vuelve, y el middleware ya registra la excepción con traza y `request_id`).
- **Errores del agente:** en el plan dije que cargar el modelo en cada previsión costaba «unos ms»; medido en local
  son ~160–190 ms de ~1,2 s (el resto es sobre todo Open-Meteo), y además repite los `InconsistentVersionWarning` de
  sklearn (modelo entrenado con 1.9.0, venv con 1.9.1: basta reentrenar). Se mantiene la carga por petición para que un
  reentrenamiento se use sin reiniciar; una caché por fecha de modificación del fichero queda como mejora. Mi ejemplo
  de `origin` mal formado (`10:30+05:30`) sí era una hora en punto en UTC; se repitió la prueba con `19:30Z`. Una nota
  escrita con `python -c` entre comillas dobles perdió el texto entre acentos graves (sustitución de comandos de bash);
  se corrigió desde un script.
- **Verificación:** `pytest -q` 408 passed (ya ningún test omitido; `tests/api/test_api.py` reescrito); cobertura de
  `api/` ≥ 94 % por fichero; uvicorn local contra `data/energy.db` y `model.joblib` reales: `/health` 200,
  `POST /forecast` 200 con 24 predicciones y `provider: mock` (`AI_PROVIDER=mock` en el entorno), `X-Request-ID`
  entrante reutilizado en el log, 422 para origen no en punto y para `explian`; OpenAPI con ambas rutas. Sin
  dependencias nuevas; `grep` de secretos solo con valores falsos de tests.
- **PR:** _(la de la fase 1, la abre el usuario al terminar la fase)_

### 2026-11-29 — Paso 1.3a: `/forecast/latest`, `/history` y `/model`; la explicación se guarda

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5` · skills `step-start`, `fastapi`, `code-review`.
- **Objetivo:** endpoints de lectura para el dashboard que no recalculen ni llamen a servicios externos, y que la
  última previsión se pueda mostrar con su explicación.
- **Prompts / proceso:** el agente detectó que `predictions` no guardaba la explicación y planteó la decisión
  (guardarla en una tabla nueva o llamar al LLM en cada vista); el usuario preguntó para qué sirve `/forecast/latest`
  y por qué se guardan todas las predicciones, y eligió guardarla. Tests primero (contrato SQL + memoria, servicio y
  API) → implementación → prueba real con uvicorn → review.
- **Aceptado:** tabla `forecasts` (una fila por ejecución, `init_schema` la crea en BD existentes sin migración);
  `PredictionRepository.latest()` y `save_explanation()` (este último para `/explain` del 1.3b) con tests de contrato
  para SQL y la falsa; `ForecastQueryService` (`services/queries.py`) con `latest_forecast`, `history` (ventana por
  defecto de 7 días, máximo 31, predicción de menor antelación por hora) y `model_info`; modelos `History` /
  `HistoryHour`; tipo `UtcDatetime` común para cuerpo y *query string*; dependencia genérica construida una vez con el
  mismo *lock*.
- **`/code-review` (8 hallazgos):** corregidos 6 — guardar primero las predicciones y luego la explicación dejaba
  una ventana en que `/forecast/latest` mostraba la ejecución sin texto y un fallo al guardar el texto tumbaba la
  previsión: ahora el servicio guarda una sola vez, tras explicar, en una transacción (cambio de comportamiento: si
  explicar falla por un *bug* no se guarda nada; test nuevo); `/history` elegía la predicción guardada la última y no
  la de menor antelación, como dice la documentación; `latest()` podía empatar por `created_at` (reloj de ~16 ms en
  Windows con Python 3.12) y desempatar al azar por un `uuid`: ahora `created_at` es estrictamente creciente (test con
  el reloj congelado); `/model` con métricas incompletas daba 500 (ahora 503 «reentrena»; el test que esperaba 500 se
  cambió porque cambió el comportamiento acordado, no para que pasara); el docstring de `History` decía que se omitían
  horas que en realidad salen; `provider`/`ai_model` como `Text`. **Pospuesto:** `/model` deserializa `model.joblib`
  entero en cada llamada (~200 ms); va con la mejora ya anotada de cachear el modelo por fecha del fichero.
- **Errores del agente:** dejé dos líneas sin sentido (un `__new__` de «relleno») en un test al escribirlo desde un
  script; se vieron al releerlo y se borraron.
- **Verificación:** `pytest -q` 455 passed; cobertura total 98,4 % (`services/queries.py` 100 %); prueba real con
  uvicorn contra `data/energy.db` (creada antes de la tabla nueva): `/forecast/latest` encontró la ejecución antigua
  sin explicación; tras `POST /forecast`, `/forecast/latest` devolvió exactamente la misma respuesta en 20 ms;
  `/history` 422 con ventana de 59 días; `/model` con las métricas reales (MAE HGB 640). El diff es de ~350 líneas
  sin tests, por encima del objetivo de 300: se entrega en dos commits.
- **PR:** _(la de la fase 1)_

### 2026-11-30 — Paso 1.3b: `POST /explain` desde el resumen guardado

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5` · skills `step-start`, `fastapi`, `code-review` (dos pasadas).
- **Objetivo:** pedir una explicación nueva para una previsión ya guardada, sin *fallback* silencioso al mock, para
  que un fallo del proveedor se vea (demo de fallo controlado).
- **Prompts / proceso:** plan aprobado (solo `{origin}`, nunca un `Forecast` enviado por el cliente) → tests primero
  → implementación → review → el usuario preguntó por qué hacía falta volver a pedir el tiempo y eligió la opción A
  → reimplementación → segunda review → prueba real con uvicorn.
- **Diseño inicial rechazado tras la review (error de diseño del agente):** `/explain` reconstruía el resumen
  volviendo a pedir a Open-Meteo el tiempo del periodo (el resumen necesita la temperatura media) y cargando el
  modelo para su MAE. Consecuencias: 502 para previsiones de más de ~3 meses aunque estén guardadas, el mismo 502 si
  falla Open-Meteo o el proveedor de IA, una temperatura que podía no ser la que usó el modelo, y un 500 si el fichero
  del modelo estaba dañado. La causa era que `forecast()` calculaba el resumen y lo tiraba.
- **Aceptado (opción A del usuario):** cada previsión guarda su `ForecastSummary` (JSON, tabla `forecast_summaries`;
  tabla propia porque `init_schema` crea tablas pero no añade columnas a la `forecasts` ya existente), también con
  `explain=false`; `/explain` lo reutiliza: no llama a Open-Meteo ni carga el modelo (28 ms frente a 195 ms en local) y
  el texto cita las cifras con las que se predijo. `PredictionRepository.latest_run(origin)` → `SavedForecast`
  (`run_id`, previsión, resumen); errores de dominio `ForecastNotFoundError` (404) y `SummaryNotStoredError` (409, para
  ejecuciones anteriores a los resúmenes); `ExplainRequest` / `ExplainResponse` (con `origin`); tipo `Origin` común con
  `/forecast`.
- **Segunda review (3 hallazgos, corregidos):** con el resumen siempre calculado, `explain=false` podía fallar si el
  tiempo no traía temperatura (antes funcionaba): ahora se guarda sin resumen y se avisa en el log; un resumen guardado
  con una forma antigua de `ForecastSummary` habría roto `/forecast/latest`: ahora se lee como ausente (409 en
  `/explain`); la fila de `/explain` del plan no tenía `origin` ni el 409.
- **Rechazados / pospuestos (aceptados por el usuario):** sin token ni límite de uso en `POST /explain` y
  `POST /forecast` (gastan cuota de NVIDIA) → anotado en el paso 6.4; `/explain` no se registra en `pipeline_runs` →
  decidir en el 2.2; dos `/explain` simultáneos sobre la misma previsión: gana el último (documentado, sin bloqueo).
  También se corrigió el plan, que decía «503 si el proveedor cae» en `/explain` cuando el contrato es 502.
- **Errores del agente:** un test llamaba a un helper que no existía (`predictions_from_another_model`), otro tenía un
  parámetro y un *fixture* sobrantes; las ediciones mezclaban finales de línea CRLF/LF y hacían que el diff pareciera
  el doble de grande: se restauraron los finales originales de las líneas sin cambios.
- **Verificación:** `pytest -q` 493 passed, cobertura 98 %; uvicorn contra `data/energy.db`: la tabla nueva se creó
  sola, `POST /forecast` con `explain=false` + `POST /explain` → 200 con el texto guardado y una sola llamada a
  Open-Meteo (la de la previsión), 404 para un origen sin previsión, 422 con un `Forecast` en el cuerpo. ~240 líneas
  sin tests.
- **PR:** _(la de la fase 1)_

### 2026-11-30 — Paso 1.4: timeouts → 504, `AI_MOCK_MODE` y 422 para orígenes fuera de la ventana de Open-Meteo

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5` · skills `step-start`, `code-review`.
- **Objetivo:** que cada fallo externo dé el código que le toca (504 si no responde a tiempo, 502 si falla, 422 si el
  error es del que llama) y poder provocar los fallos del proveedor de IA con una variable de entorno para la demo.
- **Prompts / proceso:** el agente vio que el 1.4 necesitaba `/explain` (1.3b) y preguntó el orden; el usuario lo hizo
  antes. Plan → pruebas reales antes de diseñar (ventana de Open-Meteo y forma de los *timeouts*) → tests primero
  (fallaban por nombres inexistentes) → implementación → uvicorn real → review → correcciones.
- **Comprobado antes de escribir código:** Open-Meteo acepta horas de hoy − 93 días a hoy + 15 días (peticiones reales
  el 2026-11-30); con los reintentos de urllib3 montados, un *read timeout* llega como `requests.ConnectionError` que
  envuelve `MaxRetryError(ReadTimeoutError)` y no como `requests.Timeout` (probado con un socket que no responde), así
  que un `except requests.Timeout` no lo habría visto; `huggingface_hub` convierte sus *timeouts* en
  `InferenceTimeoutError`, subclase de `TimeoutError`.
- **Aceptado:** `ExternalTimeoutError` en los dos clientes (504); `AI_MOCK_MODE=ok|down|timeout` en `Settings` y
  `MockClient` (`down` → 502 en `/explain`, `timeout` → 504 al instante; `/forecast` sigue con `mock-fallback`);
  `check_history` en el dominio, que el servicio llama antes de pedir el tiempo; `OriginOutOfRangeError` (subclase de
  `ValidationError`, 422 `origin_out_of_range`) que lanza el cliente de Open-Meteo **antes** de la petición con un día de
  margen por lado, y también si Open-Meteo responde 400 «out of allowed range». **Cambio sobre el plan:** la regla de la
  ventana vive en el cliente (es un límite de Open-Meteo) y no en `ForecastService`, que solo ordena las comprobaciones.
  Reloj inyectable en el cliente para que los tests no dependan de la fecha real.
- **Tests cambiados por cambio de comportamiento (no para que pasen):** en `test_weather_client.py` el caso `timeout`
  de «could not be reached» pasó a su propio test de 504, y el 400 «out of allowed range» que se esperaba como 502 ahora
  es 422 (el test del motivo en el mensaje usa otro 400); en `test_ai_client.py` el caso `timeout` salió de la lista de
  fallos genéricos a su test de 504.
- **`/code-review` (4 hallazgos, todos corregidos con test):** en urllib3 2.8 `NewConnectionError` y
  `NameResolutionError` son subclases de `ConnectTimeoutError`, así que una conexión rechazada o un fallo de DNS daba 504
  «no respondió en 10 s» en vez de 502 (comprobado con un host `.invalid`; se excluyen como hace `requests`); un
  *timeout* leyendo el cuerpo llega como `ConnectionError(ReadTimeoutError)` sin `MaxRetryError` y seguía siendo 502; el
  CLI `forecast` trataba `OriginOutOfRangeError` como «error inesperado» con traza y exit 1 (ahora exit 2, error de
  entrada); un reloj inyectado sin zona daba `TypeError` (ahora se lee como UTC).
- **Errores del agente:** el primer cálculo del límite futuro sumaba un día de más (`FUTURE_DAYS + 1`), lo que dejaba
  sin margen; lo vio el propio agente al comparar con el test. Un test de log usaba `caplog`, que no ve los logs cuando
  la app se crea dentro del test (`setup_logging(force=True)` cambia los *handlers*); se comprobó en stdout con
  `capsys`, que además es donde los mira la demo. Una primera ejecución de los tests de ventana falló sin cambio de código
  relevante y pasó al repetirla (probablemente caché de *bytecode* tras varias escrituras seguidas); no se repitió.
- **Pospuesto:** el *timeout* de Open-Meteo es por intento: con 3 reintentos y *backoff*, `/forecast` puede tardar
  ~45 s antes del 504 (documentado en ARCHITECTURE; revisar en el 6.4 si el dashboard necesita menos).
- **Verificación:** `pytest -q` 538 passed, cobertura 99 %; uvicorn contra `data/energy.db` y el modelo real con
  `AI_MOCK_MODE=down` y `timeout`: `POST /forecast` 200 `mock-fallback`, `POST /explain` 502 / 504 con `request_id` y la
  causa en la línea `event=error` del log; origen 2025-06-01 → 422 `origin_out_of_range` con la ventana válida; origen
  2010 → 422 `insufficient_history` sin llamar a Open-Meteo. Cliente real contra un socket mudo → `ExternalTimeoutError`.
  ~150 líneas de código cambiadas sin tests ni docs; sin dependencias nuevas; `grep` de secretos solo con valores falsos.
- **PR:** _(la de la fase 1)_

### 2026-11-30 — Paso 2.1: `/metrics` (error en vivo) y caché del modelo

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5` · skills `step-start`, `code-review`.
- **Objetivo:** comparar las previsiones guardadas con la demanda real que llega después (MAE / RMSE / MAPE, MAE por
  hora y MAE en vivo / MAE de test), base del panel de operación y de la señal de deriva del 2.4.
- **Prompts / proceso:** el usuario preguntó si la fase 2 se hacía de una vez y aceptó tres turnos (2.1 · 2.2 · 2.3+2.4).
  Plan con el contrato de `/metrics` y dos decisiones (aceptadas: la predicción más reciente por hora, como en
  `/history`; incluir modelos antiguos y listarlos en `model_versions`). El usuario preguntó qué significaba el coste de
  `ModelStore.load()` y pidió meter la caché del modelo en este paso. Tests primero (fallaban por no existir) →
  implementación → uvicorn real → review → correcciones.
- **Aceptado:** `domain/monitoring.py` (puro): `latest_prediction_per_hour`, regla que salió de `queries.history` y ahora
  comparten `/history` y `/metrics` (refactor con los tests de `/history` como red de seguridad, en verde), y
  `live_metrics` sobre `evaluate` / `mae_by_hour`; `best_model_test_mae` pasa de `services/forecast.py` al dominio y lo
  usan la explicación y `/metrics`; `LiveMetrics`; `MonitoringService.error_metrics(days)` (ventana de `days` × 24 h
  hasta la última demanda conocida; sin modelo sigue funcionando sin referencia); `GET /metrics?days=1..90` (422 fuera
  de rango; sin horas verificadas, 200 con `null`). Caché en `JoblibModelStore`: se vuelve a leer `model.joblib` solo si
  cambian inodo, fecha o tamaño, con *lock*; un reentrenamiento se usa sin reiniciar.
- **`/code-review` (3 hallazgos):** corregidos 2 — un MAE de test guardado NaN o negativo pasaba `float()` y daba 500 en
  `/metrics` (y habría roto `/forecast` por la misma validación `ge=0` del resumen): ahora se trata como desconocido;
  `model_versions` se ordenaba por nombre (`hgb-…` antes que `ridge-…` aunque sea más nuevo): ahora del más antiguo al
  más reciente (el test que esperaba el orden alfabético se cambió con el comportamiento). **Rechazado (documentado):**
  la clave de la caché no detecta un fichero reescrito *in situ* con el mismo tamaño dentro de la resolución de la fecha
  del sistema de ficheros; solo `save` escribe el modelo (de forma atómica), así que se documenta el límite en vez de
  añadir un *hash* del contenido.
- **Errores del agente:** al medir la caché con `curl localhost` salían ~210 ms por llamada y parecía no funcionar; era
  el intento IPv6 de `localhost` en Windows antes de caer a IPv4. Con `127.0.0.1` y el `latency_ms` del log de la API:
  `/model` 168 ms la primera vez y 2 ms después; `/metrics` 164 ms y ~25 ms. Un `heredoc` añadió líneas LF a
  `bootstrap.py` (CRLF); se normalizó antes de seguir.
- **Verificación:** suite rápida 574 passed en 41 s (86 s en el paso 1.4: la caché también acelera los tests que cargan
  el modelo); cobertura 99 % (`domain/monitoring.py`, `services/monitoring.py`, `model_store.py` 100 %). Prueba real con
  uvicorn contra `data/energy.db`: antes, `verified_hours: 0`; tras tres `POST /forecast` con orígenes pasados, 72 horas
  verificadas, MAE en vivo 740 MW frente a 640 MW de test (ratio 1,16), MAE por hora con 24 claves, `days=0` → 422.
  ~250 líneas de código sin tests; sin dependencias nuevas; `grep` de secretos limpio.
- **PR:** _(la de la fase 2)_

### 2026-12-04 — Paso 2.2: `/pipeline/status` y `PipelineRunRepository.recent`

- **Herramienta y modelo:** Claude Code · `claude-opus-5-5` · skills `step-start`, `code-review`.
- **Objetivo:** poder ver las últimas ejecuciones de ingesta, entrenamiento y previsión (estado, filas, error) sin
  abrir la BD; base del panel de operación (3.3), de la comprobación `last_pipeline_run` de `/health` (2.3) y de la
  prueba de la ejecución programada (4.3).
- **Prompts / proceso:** plan con el contrato (`PipelineRun`, `PipelineStatus`, `GET /pipeline/status?kind&limit`).
  El usuario preguntó para qué servían `recent`, los modelos nuevos y el endpoint antes de aprobarlo. **Decisión del
  usuario:** `/explain` no se registra como ejecución `explain` (el agente lo recomendó, pero la decisión es suya):
  `pipeline_runs` queda como registro del *pipeline* por lotes y el estado de la IA va a la comprobación `ai_provider`
  del 2.3. Tests primero (fallaban porque no existían los nombres) → implementación → uvicorn contra `data/energy.db`
  → review → correcciones.
- **Aceptado:** `RunKind` / `RunStatus` (`Literal`) y los modelos `PipelineRun` / `PipelineStatus` en el dominio;
  `RUN_KINDS` sale ahora de `RunKind` (una sola fuente). `recent(kind, limit)` en el `Protocol`, en SQL y en el *fake*,
  con tests de contrato sobre los dos; reloj inyectable (`clock`) en ambos repositorios; el *fake* guarda ahora
  `started_at` / `finished_at` como el SQL. `MonitoringService.pipeline_status` (422 si `kind` o `limit` no valen);
  `GET /pipeline/status` en `api/routers/pipeline.py`.
- **`/code-review` (6 hallazgos):** corregido 1. Con el mismo `started_at`, SQL no garantiza un orden y el *fake* sí,
  así que los tests de servicio podían ocultar un orden distinto en producción: el *fake* ya no lo promete, se documenta
  «empates sin orden» y los tests usan `TickingClock`. **Rechazados:** las cuatro lecturas de `pipeline_status` no
  comparten transacción (una respuesta un instante desfasada no importa en un panel que se refresca); índice en
  `(kind, started_at)` (la tabla crece unas pocas filas al día). **Pospuestos:** un proceso matado deja la ejecución en
  `running` para siempre (ya pasaba antes; se trata en el 2.3, `last_pipeline_run`); el texto `error` se devuelve tal
  cual y puede incluir rutas locales (riesgo ya señalado en el plan; se revisa en el 6.4).
- **Errores del agente:** el script de edición normalizó los finales de línea de `DEVELOPMENT_PLAN.md` (mezcla
  LF/CRLF) y el diff parecía tocar líneas no cambiadas; se restauraron los finales originales. Un test existente
  (`test_ingestion`) comparaba el dict completo del *fake*: se cambió para comprobar los mismos campos más
  `finished_at >= started_at`, porque el *fake* ahora tiene la forma del repositorio real.
- **Verificación:** `pytest -q` 614 passed (incluida la integración); ~140 líneas de código sin tests; sin
  dependencias nuevas; `grep` de secretos limpio (solo los falsos positivos conocidos). Prueba real con uvicorn contra
  `data/energy.db`: `last` con la ingesta (68 180 filas), el entrenamiento y la última previsión; `kind=explain` → 422
  con el cuerpo de error uniforme.
- **PR:** _(la de la fase 2)_
