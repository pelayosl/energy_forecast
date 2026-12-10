# ENERGY FORECAST — Previsión de demanda eléctrica a 24 h

[![ci](https://github.com/pelayosl/energy_forecast/actions/workflows/ci.yml/badge.svg)](https://github.com/pelayosl/energy_forecast/actions/workflows/ci.yml)

Previsión de la **demanda eléctrica horaria de España para las próximas 24 horas**, publicada cada mañana sin
intervención manual y explicada en lenguaje natural, para quien opera la red o ajusta sus compras de energía durante
el día.
Proyecto III de DSIA (Trabajo Final), construido sobre el Proyecto II.

| | |
|---|---|
| Dashboard | https://energy-forecast-dashboard-6n6k.onrender.com (la primera visita tarda ~1 min: Render despierta el servicio) |
| API | https://energy-forecast-api-6n6k.onrender.com (documentación interactiva en `/docs`; endpoints en [API](#api)) |
| Arquitectura | [`ARCHITECTURE.md`](ARCHITECTURE.md): diagrama del sistema ([imagen](docs/arquitectura_sistema.svg)), flujos y contratos de datos |
| Proceso | Plan de desarrollo: [`DEVELOPMENT_PLAN.md`](DEVELOPMENT_PLAN.md) · uso de IA: [`AI_USAGE.md`](AI_USAGE.md) |
| Entrega | [`RELEASE.md`](RELEASE.md): versión y problemas conocidos |

```text
dsia-dataset (CSV diario) ──► ingest + validación ──► BD (Postgres en Neon / SQLite en local) ──► train (sklearn)
      ──► forecast (+ tiempo previsto de Open-Meteo, + explicación de un LLM) ──► API FastAPI ──► dashboard Streamlit
      Cada día a las 05:00 UTC lo lanza GitHub Actions (POST /pipeline/run); filas rechazadas en cuarentena.
```

## Inicio rápido

Con Python 3.12, desde un clon limpio y **sin ninguna clave** (la IA es un mock y el CSV se descarga de la
release pública de `dsia-dataset`):

```bash
python -m venv .venv
source .venv/bin/activate                             # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # valores seguros por defecto; no hay que tocar nada
python -m energy_forecast.cli.bootstrap_data          # descarga y valida el CSV, carga la BD y entrena (< 1 min)
```

Después, para ver el producto (la API y el dashboard en dos terminales):

```bash
python -m energy_forecast.cli.forecast                # 24 predicciones + explicación → reports/forecast_<origen>.json
python -m uvicorn energy_forecast.api.app:create_app --factory --no-access-log   # API en http://localhost:8000/docs
python -m streamlit run dashboard/app.py              # dashboard en http://localhost:8501
```

Comprobado en un clon limpio (2026-12-09, Python 3.12): `bootstrap_data` en 17 s, `Smoke OK` contra esa API y el
dashboard cargado sin errores. Con Docker basta un comando: `docker compose up --build -d --wait` (ver [Con Docker](#api-y-dashboard)). Los detalles
de cada paso están en [Cómo ejecutar](#cómo-ejecutar).

---
## Valor de negocio

El sistema predice la **demanda eléctrica horaria de España (MW) para las próximas 24 horas**.

- **Operación de la red.** El operador del sistema tiene que casar generación y demanda en cada instante. Saber con
  unas horas de antelación cuánta demanda habrá en cada hora del día permite ajustar la reserva y prepararse para las
  rampas de la mañana y de la tarde.
- **Intradiarios y desvíos.** Lo comprado el día anterior en el mercado diario se corrige hora a hora en los mercados
  intradiarios; lo que no se corrige se paga como desvío en los mercados de ajuste, más caros. Una buena previsión del
  día en curso reduce esos desvíos.
- **Por qué es un buen problema de ML.** La demanda tiene patrones claros (hora del día, día de la semana, festivos,
  temperatura) pero también ruido y cambios de tendencia (autoconsumo solar, COVID, el apagón de abril de 2025), con
  datos abiertos de varios años.

**Qué decisión apoya.** A las 05:00 UTC (06:00-07:00 en España) la previsión ya está guardada. Cubre las 24 horas
siguientes a la última hora con demanda publicada, que llega con unas horas de retraso: en la práctica, **el día en
curso**. El dashboard muestra la demanda prevista hora a hora, el pico y el valle, cuánto cambia frente a la misma
franja de la semana anterior y un texto que lo explica (festivo, temperatura, fin de semana). Con eso, un operador
ajusta la reserva y se prepara para las rampas, y una comercializadora corrige en los intradiarios lo que compró el
día anterior. No sirve para pujar en el mercado diario de mañana, que cierra a las 12:00 y necesita las horas del día
siguiente: para eso haría falta un horizonte de unas 48 h (ver [Mejoras posibles](#mejoras-posibles)). El modelo se equivoca de media **640 MW (2,3 %)** en 2026, un
55 % menos que repetir la semana anterior (ver [Métricas](#métricas)); el dashboard enseña además el error real de
los últimos días y avisa de deriva o de que el tiempo previsto no estaba disponible, para saber cuánto fiarse de la
previsión de hoy.

Un horizonte de 24 h desde la última hora conocida permite una estrategia directa con un único modelo (ver "Modelo").
El Proyecto II construyó el núcleo (datos, modelo, previsión y explicación); el Proyecto III añade la API, el
dashboard, la monitorización y el despliegue.

## Datos

El CSV de entrada es `energy_weather_es_hourly.csv`, generado por [`dsia-dataset`](https://github.com/pelayosl/dsia-dataset):
la demanda eléctrica horaria de España (Energy-Charts) combinada con meteorología (Open-Meteo, media ponderada de 5 ciudades).

- **Periodo:** desde el 1 de enero de 2019 (UTC) hasta la última hora con demanda disponible al generarlo.
- **Filas:** una por hora, ordenadas por `time_utc` y sin huecos (unas 68.000 filas hasta octubre de 2026).
- **Columnas:** `time_utc`, `time_local`, `load_mw` (objetivo), 5 variables meteorológicas e indicadores
  (`is_holiday`, `covid_flag`, `load_interpolated`, `weather_interpolated`). El contrato está en
  [`energy_forecast/domain/schema.py`](energy_forecast/domain/schema.py) y la descripción completa en el README de `dsia-dataset`.

### Cómo obtener el CSV

El CSV **no está en este repositorio** (pesa unos 7 MB y se regenera). La forma más rápida es no generarlo: el
`DATASET_PATH` de `.env.example` apunta a la copia que `dsia-dataset` publica cada día en su release
`dataset-latest` (la misma que usa el despliegue), así que `cp .env.example .env` basta. Para generarlo en local:

```bash
git clone https://github.com/pelayosl/dsia-dataset.git
cd dsia-dataset
uv sync
uv run python -m src.build_dataset --start 2019-01-01   # generación completa (20-40 min la primera vez)
uv run python -m src.build_dataset --update             # después, solo las horas nuevas
```

El resultado queda en `dsia-dataset/data/output/energy_weather_es_hourly.csv`. Para usarlo, apunta `DATASET_PATH` del `.env`
a ese fichero. Las rutas relativas se resuelven desde la raíz del repositorio. Con los dos repositorios clonados en la misma carpeta:

```dotenv
DATASET_PATH=../dsia-dataset/data/output/energy_weather_es_hourly.csv
```

Así, cada `--update` de `dsia-dataset` se refleja en la siguiente ejecución de `ingest`, sin copiar ficheros.
Alternativas: copiar el CSV a `data/` (la ruta por defecto, ignorada por git) o poner en `DATASET_PATH`
una URL `http(s)://` o `file://` al CSV.

Hace falta el dataset **completo**: la partición temporal entrena con 2019-2024, valida con 2025 y evalúa con 2026.
La muestra de un año del Proyecto I no cubre esos periodos.

Los tests **no necesitan el CSV completo**: generan datos sintéticos en memoria (fixtures de `tests/conftest.py`) y
los escriben en carpetas temporales. Solo los tests de integración del validador y del pipeline completo
(`tests/test_integration.py`) leen la muestra real de un año del Proyecto I
(`data/energy_weather_es_hourly_sample.csv`, abril de 2025 a marzo de 2026), copiada del Proyecto I y versionada en
este repositorio. El dataset completo y la base de datos locales de `data/` no se versionan.

Licencias:

- Energy-Charts (Fraunhofer ISE), CC BY 4.0, con datos de ENTSO-E sujetos a sus condiciones de uso.
- Open-Meteo, CC BY 4.0; la API gratuita es solo para uso no comercial.

## Modelo

Regresión supervisada sobre serie temporal con scikit-learn.

### Estrategia: directa con lags ≥ 24 h

A partir de un origen T (última hora con demanda real conocida) se predicen las 24 horas siguientes. Todas las
features usan lags de al menos 24 h, así que son conocidas en T: **un único modelo** predice las 24 filas de una vez,
sin realimentar sus propias predicciones (sin estrategia recursiva ni 24 modelos).

### Features

| Grupo | Features |
|---|---|
| Lags | `lag_24`, `lag_48`, `lag_168` |
| Medias móviles | Media de las 24 h y de las 168 h anteriores, con la ventana terminando como muy tarde en T |
| Calendario (hora local) | `hour`, `weekday`, `month` (categóricas), `is_holiday` (festivos nacionales), `is_weekend` |
| Meteorología de la hora objetivo | `temperature_2m`, `relative_humidity_2m`, `wind_speed_10m`, `shortwave_radiation`, `precipitation` |
| Otros | `covid_flag` |

El entrenamiento y la previsión usan **el mismo código** (`domain/features.py`) para construir las features, así no
hay diferencias entre lo que ve el modelo al entrenar y al predecir. Se entrena con la meteorología **observada** y se
predice con la **previsión** de Open-Meteo: es una fuente de error adicional en producción (ver "Limitaciones conocidas").

Las filas con `load_mw` a NaN (apagón del 28-29 de abril de 2025) o fuera de rango no se usan como objetivo, pero se
conservan para calcular los lags. El periodo COVID se mantiene, con `covid_flag` como feature.

### Modelos comparados y partición temporal

| Modelo | Clase | Papel |
|---|---|---|
| `naive` | Naive estacional: predice `lag_168` (la misma hora de la semana anterior) | Suelo mínimo |
| `ridge` | `Ridge` con one-hot del calendario y *splines* sobre la temperatura | Referencia interpretable |
| `hgb` | `HistGradientBoostingRegressor` con el calendario como categóricas | Candidato principal |

Partición **temporal, nunca aleatoria**: train 2019-2024, validación 2025, test 2026. Cada candidato se entrena dos
veces:

1. con train, midiendo en validación: **el modelo se elige por el MAE de validación**;
2. con train + validación, midiendo en test: son las métricas que se reportan. El test nunca interviene en la elección.

El modelo guardado en `models/model.joblib` es el elegido, entrenado con train + validación (2019-2025), y es
exactamente el que describe `reports/metrics.json`. `train --tune` ajusta antes los hiperparámetros de Ridge y HGB con
`GridSearchCV` + `TimeSeriesSplit(3)` sobre train + validación.

### Métricas

Resultados de [`reports/metrics.json`](reports/metrics.json) (modelo `hgb-20261112T001643Z`, dataset completo hasta el
11 de octubre de 2026). Test: del 1 de enero al 11 de octubre de 2026.

| Modelo | MAE validación (MW) | MAE test (MW) | RMSE test (MW) | MAPE test |
|---|---|---|---|---|
| `naive` | 1.412 | 1.424 | 2.121 | 5,09 % |
| `ridge` | 927 | 962 | 1.323 | 3,51 % |
| **`hgb`** (guardado) | **611** | **640** | **937** | **2,28 %** |

El HGB reduce el MAE del baseline un 55 % y el de Ridge un 33 %. El error de validación (2025) y el de test (2026)
son parecidos, así que no hay señales de sobreajuste a la validación. El MAE por hora del día del modelo final
(`mae_by_hour`) va de 360 MW a las 4:00 a 929 MW a las 13:00; la causa se analiza en "Limitaciones conocidas".

El modelo `.joblib` no se versiona (`*.joblib` está en `.gitignore`): se regenera con `train` a partir del dataset.
`reports/metrics.json` sí se versiona como evidencia de las métricas anteriores.

## Borde IA (NVIDIA API Catalog)

Después de la predicción sklearn, un LLM redacta una **explicación breve en lenguaje natural** de las 24 predicciones
para una persona. El LLM **no sustituye** al modelo sklearn ni calcula cifras:

1. El dominio calcula un `ForecastSummary` (`domain/summary.py`): periodo en hora local, pico y valle, demanda media,
   variación frente a las mismas horas de la semana anterior, temperatura media prevista, festivo o fin de semana y
   MAE del modelo en test, todo ya redondeado.
2. `AIClient.explain(summary)` solo redacta ese resumen (prompt de sistema: *"Use only the data provided and do not
   invent figures"*).

| Campo | Valor |
|---|---|
| Proveedor | **NVIDIA API Catalog** (`https://integrate.api.nvidia.com/v1`, compatible con OpenAI) |
| Cliente | `huggingface_hub.InferenceClient(base_url=..., api_key=NVIDIA_API_KEY)`, el mismo del curso |
| Tarea | **`chat_completion`** |
| Modelo | **`nvidia/nemotron-3.5-super-vl-120b-a12b`** (configurable con `NVIDIA_MODEL`) |
| Parámetros | `max_tokens=200`, `temperature=0.3`, razonamiento desactivado (`enable_thinking=False`), *timeout* de 20 s |
| Por defecto, tests y CI | **`mock`** (`AI_PROVIDER=mock`): plantilla determinista, sin red ni claves |

**Por qué NVIDIA y no Hugging Face.** El enunciado admite "otro proveedor API documentado". En noviembre de 2026 el
modelo del curso (`mistralai/Mistral-7B-Instruct-v0.3`) no tenía ningún proveedor activo en Hugging Face y las cuentas
gratuitas de HF ya no incluyen créditos para Inference Providers. El catálogo de NVIDIA es gratuito para prototipos y se
usa con el mismo `InferenceClient` cambiando solo `base_url`.
Condiciones: solo para prototipos, investigación y pruebas, con límite de peticiones por minuto.

**Activar el proveedor real** en el `.env`:

```dotenv
AI_PROVIDER=nvidia
NVIDIA_API_KEY=nvapi-...    # de https://build.nvidia.com, nunca en el repositorio
NVIDIA_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
```

Con `AI_PROVIDER=nvidia` y sin clave, la configuración es inválida y los CLIs terminan con exit code `2`.

**El LLM no está en el camino crítico.** Si NVIDIA falla (red, *timeout*, 401, 429, 5xx, respuesta vacía o cortada),
la previsión no falla: se registra el error en el log y se usa la explicación del mock con `provider: "mock-fallback"`.
Con `forecast --no-explain` no se llama al proveedor.

**Demo de fallo controlado (sin red ni claves).** `AI_MOCK_MODE` hace fallar al mock como fallaría el proveedor real:

```bash
AI_MOCK_MODE=down uvicorn energy_forecast.api.app:create_app --factory --no-access-log      # o timeout
curl -X POST localhost:8000/forecast   # 200, "provider": "mock-fallback": la previsión no cae
curl -X POST localhost:8000/explain    # 502 upstream_error (504 upstream_timeout con timeout) + request_id
```

El log de la API tiene la causa real en la línea `event=error ... request_id=<el de la respuesta>`.

## Instalación

```bash
python -m venv .venv                   # Python 3.12 (ver .python-version)
pip install -r requirements-dev.txt    # dependencias + herramientas de test (solo ejecución: requirements.txt)
cp .env.example .env   # todo opcional; valores seguros (IA mock, CSV publicado). Ver "Cómo obtener el CSV"
```

## Cómo ejecutar

Desde la raíz del repositorio, en este orden (no hace falta ninguna clave: por defecto `AI_PROVIDER=mock`):

```bash
python -m energy_forecast.cli.bootstrap_data   # ingest + train si no hay modelo: estado listo desde un clon limpio
python -m energy_forecast.cli.forecast         # últimas 336 h + meteo prevista → 24 predicciones + explicación
```

`bootstrap_data` es el mismo comando que usan el job de integración de CI y el build del despliegue. Equivale a los
dos pasos por separado:

```bash
python -m energy_forecast.cli.ingest     # CSV → validación → observations (idempotente); rechazadas → rejected_observations
python -m energy_forecast.cli.train      # BD → 3 modelos → models/model.joblib + reports/metrics.json
```

| CLI | Opciones | Exit codes |
|---|---|---|
| `bootstrap_data` | `--input RUTA_O_URL` (sustituye `DATASET_PATH`), `--retrain` (entrena aunque ya haya modelo). No predice: el build no depende de Open-Meteo | `0` ok · `2` configuración inválida · si no, el código del primer paso que falle |
| `ingest` | `--input RUTA_O_URL` (sustituye `DATASET_PATH`) | `0` ok · `2` fichero inexistente o schema inválido · `1` error inesperado |
| `train` | `--tune` (búsqueda de hiperparámetros, más lenta) | `0` ok · `2` sin datos suficientes para train/validación/test · `1` error inesperado |
| `forecast` | `--origin 2026-10-11T19:00:00+00:00` (por defecto, la última hora con demanda), `--no-explain` | `0` ok (también con Open-Meteo caído: usa el tiempo de una semana antes, paso 6.0b) · `2` sin modelo, sin historia suficiente u origen inválido · `1` Open-Meteo caído sin tiempo de respaldo, o error inesperado |
| `pipeline` | `--train auto\|always\|never`, `--no-explain` (ver "Automatización") | `0` ok · el código del primer paso que falle |
| `forecast_from_here` | `URL` de la API desplegada; `PIPELINE_TOKEN` en el entorno (paso 6.0c, ver "Limitaciones conocidas") | `0` ok · `2` sin `PIPELINE_TOKEN` · `1` la API, u Open-Meteo desde aquí, falló |

Todos aceptan `--log-file RUTA` (copia del log en un fichero) y `-v` (nivel `DEBUG`). Cada ejecución queda registrada
en la tabla `pipeline_runs` (tipo, estado, filas y error). Las filas que la ingesta rechaza quedan en cuarentena en
`rejected_observations` (fila original, motivo y `run_id`) y su número sale en `/pipeline/status` (`rows_rejected`);
para reprocesarlas se corrige el CSV y se vuelve a ingerir.

`forecast` necesita que el origen esté dentro del rango que sirve Open-Meteo (unos 3 meses hacia atrás y 15 días hacia
delante). Para predecir "mañana" basta con actualizar los datos (`build_dataset --update` en `dsia-dataset` +
`ingest`); no hace falta reentrenar.

### API y dashboard

```bash
python -m uvicorn energy_forecast.api.app:create_app --factory --no-access-log   # API en http://localhost:8000 (/docs)
python -m streamlit run dashboard/app.py                                        # dashboard en http://localhost:8501
```

En producción (Render) son los mismos comandos, solo cambian el puerto (`$PORT`, que pone la plataforma) y la
interfaz de escucha; no hay ramas de código para producción:

```bash
python -m uvicorn energy_forecast.api.app:create_app --factory --no-access-log --host 0.0.0.0 --port $PORT
python -m streamlit run dashboard/app.py --server.port $PORT --server.address 0.0.0.0   # con API_URL = URL de la API
```

Ensayo hecho (2026-12-08) en un clon limpio con Python 3.12 y solo `requirements.txt`: `bootstrap_data` desde la URL
del dataset (~20 s, 69 568 filas, HGB con MAE de test 635 MW), los dos comandos con `PORT` exportado, `/health` en
`ok`, `POST /forecast` 200 y las dos vistas del dashboard cargadas contra esa API.

**Smoke test.** [`scripts/smoke_test.py`](scripts/smoke_test.py) dice si un despliegue es usable (solo biblioteca
estándar: no hace falta instalar el proyecto). Espera a que `/health` responda (hasta 5 min, como `trigger_pipeline.sh`: una
instancia gratuita de Render tarda en despertar), exige que los checks `model` y `database` estén en `ok` (los demás `degraded` salen
como aviso), lee la última previsión guardada (`GET /forecast/latest`) y comprueba su contrato (24 horas consecutivas desde `origin` + 1 h) y lee
`/metrics`. Cada línea lleva el `request_id` de la llamada para buscarla en el log de la API. Exit code `0` = usable,
`1` = algún check falla, `2` = uso incorrecto. Una redirección (p. ej. `http://` → `https://`) no se
sigue: se informa con su destino, para usar esa URL. En Actions, el workflow manual `smoke` lo lanza contra la variable
`PROD_URL`.

```text
$ python scripts/smoke_test.py http://127.0.0.1:10000
PASS wake: /health answered after 1 attempt(s), 0 s
PASS health: status ok, version 0.1.0 (request_id 99a2f7fcb7644377b9f33a5ef74b6cc4)
PASS forecast: 24 h from 2026-12-08T15:00:00Z, model hgb-20261208T213905Z, provider mock (request_id 69eb3430...)
PASS metrics: 0 verified hours in 7 days, test MAE 635 MW, drift None (request_id ec35446e...)
Smoke OK
```

Solo lee: no llama a Open-Meteo (que limita por día la IP compartida de Render) ni a la IA de pago (paso 6.0; hasta
el 5.6 hacía un `POST /forecast`). Sin ninguna previsión guardada falla con 404: en un despliegue con la base de datos
vacía, lanzar antes `daily-pipeline` a mano.

**Con Docker (alternativa local al despliegue).** Si Render falla, el mismo producto arranca con un solo comando
([`docker-compose.yml`](docker-compose.yml), una imagen [`Dockerfile`](Dockerfile) con Python 3.12 y los mismos
comandos de arranque que en Render; requiere Docker Compose 2.24 o posterior):

```bash
docker compose up --build -d --wait   # dashboard en http://localhost:8501, API en http://localhost:8000
python scripts/smoke_test.py http://localhost:8000
docker compose down                    # conserva datos y modelo (volúmenes); `down -v` empieza de cero
```

- Un servicio `bootstrap` se ejecuta una vez antes de la API: ingiere el CSV publicado y reentrena, como cada build
  de Render, para que un cambio de código no use un modelo entrenado con el código anterior, y guarda una previsión
  (el dashboard solo muestra previsiones; en Render la hace la ejecución diaria); con `AI_PROVIDER=nvidia` en `.env`,
  eso es una llamada de pago a la IA en cada `up`. Sin red (p. ej. una demo offline),
  si ya hay un modelo de un `up` anterior, la API arranca con los datos y el modelo de los volúmenes.
- Datos (SQLite), modelo e informes viven en volúmenes con nombre. El compose también fija `MODEL_PATH` y
  `REPORTS_DIR` a esos volúmenes.
- `.env` es opcional y se lee al arrancar, nunca se copia a la imagen (`.dockerignore`): con él, por ejemplo,
  `AI_PROVIDER=nvidia` y su clave; sin él, la IA es el mock.
- `DATABASE_URL` y `DATASET_PATH` los fija el compose por encima de `.env`, para que los contenedores nunca usen la
  base de datos desplegada (Neon) ni una ruta del CSV que solo existe en el host.

Ensayo (2026-12-09, desde cero): todo arriba y sano en ~2 min, incluida la imagen; `Smoke OK`; las dos vistas del
dashboard sin errores contra la API del compose; tras `down` + `up` sigue la última previsión.

El dashboard solo habla HTTP con la API de `API_URL` (por defecto `http://localhost:8000`); ver
[`dashboard/README.md`](dashboard/README.md). Tiene dos vistas: **Forecast** (la previsión de 24 h que guarda la
ejecución diaria, picos, comparación con la semana anterior, explicación IA, que se puede regenerar, e histórico; el
dashboard no lanza previsiones, paso 6.0) y **Operations** (`/health`, error en vivo y deriva, ejecuciones del
pipeline, ficha del modelo y llamadas fallidas con su `request_id`).

**Prueba de que el dashboard usa el backend real.** Cada llamada del dashboard lleva su propio `X-Request-ID` y el
`User-Agent` `energy-forecast-dashboard/<versión>`, y la API escribe una línea por petición con el primer token de ese
`User-Agent` en `client=`. Este es el log de la API al abrir las dos vistas (2026-12-07, contra `data/energy.db`; la
primera línea es un `curl` de comprobación):

```text
event=request method=GET path=/health status=200 latency_ms=134.4 request_id=028870d5411646d2942fd7b4afb7b09f client=curl/8.7.1
event=request method=GET path=/forecast/latest status=200 latency_ms=9.7 request_id=1b13c47824b7415094830e6727c5f276 client=energy-forecast-dashboard/0.1.0
event=request method=GET path=/history status=200 latency_ms=28.3 request_id=cce921796bb74bbfb7d1835080c2f0be client=energy-forecast-dashboard/0.1.0
event=request method=GET path=/health status=200 latency_ms=24.9 request_id=9c603a6cb9aa4b05ae4fee28777c3aa7 client=energy-forecast-dashboard/0.1.0
event=request method=GET path=/metrics status=200 latency_ms=82.6 request_id=97b692739ac741b19c3ae3631d49b67d client=energy-forecast-dashboard/0.1.0
event=request method=GET path=/model status=200 latency_ms=62.3 request_id=cc7b16fce77749e2a622aae5f194dd55 client=energy-forecast-dashboard/0.1.0
event=request method=GET path=/pipeline/status status=200 latency_ms=9.1 request_id=d9bc34ed653b42c4b47e15d9000e20ad client=energy-forecast-dashboard/0.1.0
```

Cuando una llamada falla, el dashboard muestra el mismo `request_id` (y la vista *Operations* lo lista), así que se
puede buscar en este log junto a la causa del error. Un test lo comprueba contra la app real
(`tests/dashboard/test_api_client.py`). Para la demo de fallo controlado, ver [`dashboard/README.md`](dashboard/README.md).

### Automatización

**Orquestador.** `python -m energy_forecast.cli.pipeline` ejecuta los pasos en orden: un paso solo corre si el
anterior terminó bien, y el pipeline devuelve el exit code del error que lo paró (`2` entrada, `1` sistema). Así
nunca se publica una previsión hecha con una ingesta fallida. La orquestación vive en `PipelineService`, el mismo
servicio que usan `bootstrap_data` y la ejecución programada de la API.

```text
ingest ──ok──► train (si hace falta) ──ok──► forecast ──ok──► exit 0
   └─error─ STOP       └─error─ STOP             └─error─ STOP (exit según el error: 2 entrada · 1 sistema)
```

- `--train auto` (por defecto): entrena solo si no hay modelo guardado. Entrenar es el paso lento y el modelo no
  necesita cambiar cada día.
- `--train always`: reentrena en cada ejecución. `--train never`: nunca entrena.
- Cada paso sigue registrándose en `pipeline_runs`; con `--log-file` todos escriben en el mismo log.

**Ejecución desatendida.** [`scripts/run_pipeline.sh`](scripts/run_pipeline.sh) envuelve el orquestador para cron
(`set -euo pipefail`, log diario en `logs/pipeline_<fecha>.log`, que no se versiona). Si se define
`DSIA_DATASET_DIR`, antes actualiza el dataset con `build_dataset --update`; si eso falla, no ejecuta el pipeline.

```bash
PYTHON=.venv/bin/python DSIA_DATASET_DIR=../dsia-dataset bash scripts/run_pipeline.sh
```

Línea de crontab para ejecutarlo cada día a las 06:15 (rutas absolutas, porque cron no carga tu entorno):

```text
15 6 * * * PYTHON=/ruta/energy_forecast/.venv/bin/python DSIA_DATASET_DIR=/ruta/dsia-dataset bash /ruta/energy_forecast/scripts/run_pipeline.sh
```

En Windows, el equivalente es una tarea del Programador de tareas que ejecute
`ruta\.venv\Scripts\python.exe -m energy_forecast.cli.pipeline --log-file logs\pipeline.log` con la raíz del
repositorio como carpeta de inicio (o el script anterior con el `bash.exe` de Git for Windows).

El orquestador es deliberadamente simple: un script y una línea de cron, sin Airflow ni similares. CI y cron
tienen papeles distintos: el CI comprueba el código en cada push; cron ejecuta la corrida de datos.

**Desplegado: GitHub Actions + `POST /pipeline/run`.** En Render no hay cron gratuito ni terminal, así que la corrida
diaria la lanza [`.github/workflows/daily-pipeline.yml`](.github/workflows/daily-pipeline.yml) (05:00 UTC, y a mano
con *Run workflow*; a las 08:00 UTC se reintenta solo si ese día no hay una previsión correcta hecha con el tiempo
de Open-Meteo, comprobado con
[`scripts/forecast_ran_today.py`](scripts/forecast_ran_today.py), porque Open-Meteo puede agotar la cuota diaria de la
IP de Render): llama a la API desplegada con [`scripts/trigger_pipeline.sh`](scripts/trigger_pipeline.sh), que
primero la despierta con `GET /health` y luego hace un único `POST /pipeline/run` con `Authorization: Bearer
<PIPELINE_TOKEN>`. La API ejecuta el mismo `PipelineService` que el CLI y **espera a que termine**, así que el job sale
en rojo si la corrida falla (con el `request_id` para buscarla en los logs) y la corrida queda en
`GET /pipeline/status` y en la vista de operación del dashboard. Configuración en GitHub (*Settings → Secrets and
variables → Actions*): variable `PROD_URL` (URL de la API) y secreto `PIPELINE_TOKEN` (el mismo valor que en Render).
Sin `PROD_URL` el job se salta. Sin `PIPELINE_TOKEN` en el servidor el endpoint responde 503 (desactivado).

| | Local | Desplegado |
|---|---|---|
| Quién lo lanza | cron / Programador de tareas | GitHub Actions (`schedule` + `workflow_dispatch`) |
| Qué ejecuta | `scripts/run_pipeline.sh` → CLI `pipeline` | `scripts/trigger_pipeline.sh` → `POST /pipeline/run` |
| Dónde se ve el resultado | `logs/pipeline_<fecha>.log`, exit code | Job de Actions, logs de la API, `/pipeline/status`, dashboard |

Para probarlo en local, con la API arrancada y `PIPELINE_TOKEN` definido en ella y en la terminal:

```bash
PIPELINE_TOKEN=... bash scripts/trigger_pipeline.sh http://127.0.0.1:8000 '{"explain": false}'
```

### Ejemplo de salida

`reports/forecast_<origen en UTC>.json` sigue el contrato de salida de [`ARCHITECTURE.md`](ARCHITECTURE.md) (§4.2), con la misma
forma que las respuestas de `POST /forecast` y `GET /forecast/latest`. Ejemplo real con el proveedor NVIDIA (del
Proyecto II, recortado a 3 de las 24 predicciones; desde el paso 6.0b la previsión incluye además `weather_source`,
de dónde salió el tiempo):

```json
{
  "origin": "2026-10-11T19:00:00Z",
  "predictions": [
    {"time_utc": "2026-10-11T20:00:00Z", "predicted_mw": 25237.934343697445},
    {"time_utc": "2026-10-11T21:00:00Z", "predicted_mw": 23313.47730429577},
    {"time_utc": "2026-10-11T22:00:00Z", "predicted_mw": 21130.50553684999}
  ],
  "model_version": "hgb-20261112T001643Z",
  "explanation": "The demand forecast covers the period from October 11, 2026, at 22:00 to October 12, 2026, at 21:00 local time. Peak demand is expected to reach 26,284 MW at 21:00 on October 12, while the valley is projected at 18,783 MW at 04:00 on the same day. The mean demand is forecast at 21,874 MW, representing a 19.2% decrease compared to the previous week. This forecast occurs during a holiday and weekend with a mean temperature of 20.2°C and a model mean absolute error of 640 MW.",
  "provider": "nvidia",
  "ai_model": "nvidia/nemotron-3.5-super-vl-120b-a12b"
}
```

Con el mock, `provider` es `"mock"`, `ai_model` es `null` y la explicación es una plantilla en inglés con las mismas
cifras. Con `--no-explain`, los tres campos son `null`. El CLI imprime además las 24 predicciones en hora local.

Los informes `forecast_*.json` no se versionan: se regeneran con cada ejecución.

## API

FastAPI, con documentación interactiva en `/docs` (local: http://localhost:8000/docs; desplegada:
https://energy-forecast-api-6n6k.onrender.com/docs). Las respuestas son los contratos de
[`ARCHITECTURE.md`](ARCHITECTURE.md) §4.2.

| Endpoint | Qué devuelve o hace | Quién lo usa |
|---|---|---|
| `GET /health` | Estado del servicio (siempre 200): versión y checks de modelo, BD, última ejecución, proveedor IA y deriva | Render, smoke test, vista *Operations* |
| `GET /forecast/latest` | La última previsión guardada: 24 horas, explicación, `provider`, `weather_source`; 404 si no hay ninguna | Vista *Forecast* |
| `GET /history?start&end` | Demanda real y prevista por hora (ventana de hasta 31 días) | Vista *Forecast* |
| `GET /metrics?days=7` | Error real (MAE) de las previsiones frente a la demanda conocida y aviso de deriva | Vista *Operations* |
| `GET /model` | Versión, métricas de test y MAE por hora del modelo guardado | Vista *Operations* |
| `GET /pipeline/status?kind&limit` | Últimas ejecuciones de ingesta, entrenamiento y previsión, con filas rechazadas | Vista *Operations*, reintento de las 08:00 |
| `POST /forecast` | Hace una previsión nueva (llama a Open-Meteo y a la IA) y la guarda | Pruebas y `/docs`; el dashboard no la usa |
| `POST /explain` | Explicación nueva de una previsión guardada (solo llama a la IA) | Botón *Regenerate explanation* |
| `POST /pipeline/run` | Con `Authorization: Bearer <PIPELINE_TOKEN>`: ingesta → entrenamiento si falta modelo → previsión; acepta `weather` (paso 6.0c) | GitHub Actions `daily-pipeline`, `forecast_from_here` |

Todos los errores tienen el mismo cuerpo, `{"error": {"code", "message", "request_id"}}`, con el `request_id` también
en la cabecera `X-Request-ID` y en el log de la API; los datos inválidos son 422 y los fallos de un servicio externo
502/504. `POST /forecast` y `POST /explain` no piden token y comparten un límite de 6 llamadas por minuto (429
`rate_limited`, con `Retry-After`), porque cada una puede gastar una llamada a la IA de pago (tabla completa en [`ARCHITECTURE.md`](ARCHITECTURE.md) §4.2).

## Despliegue

Render, plan gratuito, región Frankfurt. Todo está declarado en el Blueprint [`render.yaml`](render.yaml).

| | |
|---|---|
| API | https://energy-forecast-api-6n6k.onrender.com (`/docs`, `/health`) |
| Dashboard | https://energy-forecast-dashboard-6n6k.onrender.com |
| Versión | `1.0.0` (tag `v1.0.0`; candidata anterior `0.9.0rc1`); la devuelve `/health` en `version` |
| Rama desplegada | `main` (la del Blueprint): cada merge en ella se despliega solo; las ramas de fase no |
| Build (API) | `pip install -r requirements.txt && python -m energy_forecast.cli.bootstrap_data`: ingiere el CSV publicado en Neon (sin duplicar) y entrena el modelo |
| Arranque | los comandos de [API y dashboard](#api-y-dashboard) con `--host 0.0.0.0 --port $PORT` |
| Base de datos | Postgres en Neon (`DATABASE_URL`); el modelo vive en el disco efímero y se reentrena en cada build |
| Smoke | `python scripts/smoke_test.py https://energy-forecast-api-6n6k.onrender.com`, o el workflow manual `smoke` |
| Ejecución diaria | workflow `daily-pipeline` (05:00 UTC, reintento a las 08:00 si falló) → `POST /pipeline/run` con `PIPELINE_TOKEN` |

**Variables.** Las que no son secretas tienen su valor en `render.yaml` (`DATASET_PATH`, `AI_PROVIDER=nvidia`,
`LOG_LEVEL`). Las secretas nunca están en el repositorio:

- `NVIDIA_API_KEY` y `DATABASE_URL` se introducen a mano en *Environment* del servicio.
- `PIPELINE_TOKEN` lo genera Render; la misma cadena va en el secreto `PIPELINE_TOKEN` de GitHub.
- El dashboard solo necesita `API_URL` (la URL pública de la API).

En GitHub, además, la variable `PROD_URL` (la URL de la API) la usan `daily-pipeline` y `smoke`.

**Publicar una versión.**

1. Subir `__version__` en [`energy_forecast/__init__.py`](energy_forecast/__init__.py) y la fila *Versión* de esta
   tabla (un test comprueba que coinciden).
2. Hacer commit y push a la rama desplegada: Render construye y despliega solo.
3. Crear y subir el tag: `v` + la versión, con `rcN` escrito `-rcN` (`0.9.0rc1` → `v0.9.0-rc1`, `1.0.0` → `v1.0.0`):
   `git tag v1.0.0 && git push origin v1.0.0`.
4. Cuando el despliegue esté *Live* en Render, pasar el smoke test con la versión esperada; falla si sigue en marcha la
   anterior (Render la mantiene mientras construye la nueva):
   `python scripts/smoke_test.py https://energy-forecast-api-6n6k.onrender.com --expect-version 1.0.0`.

**Volver atrás (rollback).**

1. En Render, API → *Events* (o *Deploys*) → el último despliegue bueno → **Rollback** → *Rollback to this deploy*.
   Reutiliza el build de ese despliegue sin reconstruir, con su código, su modelo y sus variables.
2. Pasar el smoke test con `--expect-version <versión anterior>`.
3. Un rollback desde el dashboard **desactiva el auto-deploy**, para que el siguiente commit no deshaga la vuelta
   atrás. Para volver a la versión nueva (o cuando el arreglo esté en la rama): *Settings* → *Auto-Deploy* →
   **On Commit** → *Save Changes*, y después **Manual Deploy → Deploy latest commit**. Reactivar el auto-deploy no
   despliega nada por sí solo; los commits siguientes sí se despliegan solos.

**Ensayo del rollback (2026-12-09, API).**

| Hora (UTC) | Paso | Resultado |
|---|---|---|
| 12:08 | Despliegue de `v0.9.0-rc1` (commit `cb444d4`, build completo ~2,5 min) | `Smoke OK`, `/health` con versión `0.9.0rc1` |
| 12:28 | Rollback al despliegue anterior (commit `6864dfa`) desde el dashboard | En marcha en **51 s** (sin build); `/health` con `0.1.0`, `model` y `database` en `ok`; auto-deploy desactivado |
| 12:36 | Auto-deploy activado de nuevo + *Deploy latest commit* | `0.9.0rc1` otra vez en 2 min (con build) |

Durante el ensayo, el `POST /forecast` del smoke test falló dos veces con 502: Open-Meteo respondió 429 *Daily API
request limit exceeded*. La cuota diaria por IP la consumen otros usuarios de Render que comparten la IP de salida;
no es un fallo de la versión. Los checks de salud, modelo, base de datos y métricas pasaron en las dos versiones.

El dashboard se despliega desde la misma rama, pero solo habla HTTP con la API: basta con volver atrás la API, salvo
que la versión nueva cambiara un contrato que el dashboard use; entonces se vuelve atrás también el dashboard, igual.

Neon no vuelve atrás con el código: un rollback solo es seguro mientras el esquema no cambie de forma incompatible.
Hoy solo se añaden tablas, nunca se quitan ni se cambian columnas.

## Tests

```bash
pip install -r requirements-dev.txt         # requirements.txt + pytest y pytest-cov
pytest -q -m "not integration"              # suite rápida, sin red ni claves: la que corre en CI
pytest -q                                   # todos, incluidos los de integración (algunos con red)
pytest -q -m "not integration" --cov=energy_forecast --cov-report=term-missing --cov-fail-under=80   # como el CI
```

| Tipo | Qué cubre |
|---|---|
| Dominio | `validator`, features (sin fugas del futuro), métricas, modelos candidatos y partición, inferencia de 24 h, resumen |
| Modelo sklearn | Carga e inferencia de un modelo pequeño entrenado en un fixture (`small_trained_model` + `JoblibModelStore`) |
| Servicios | Ingesta, entrenamiento y previsión de extremo a extremo con *fakes* (`tests/fakes.py`) de todos los `Protocol` |
| Infraestructura | Repositorios SQL sobre SQLite en `tmp_path` (y los mismos tests de contrato contra los *fakes*), CSV, `JoblibModelStore`, Open-Meteo y NVIDIA con clientes HTTP falsos |
| CLIs | Exit codes y salidas de `ingest`, `train` y `forecast` con la configuración apuntando a `tmp_path`; `pipeline` y `bootstrap_data` con los pasos reales (exit code y ejecuciones registradas en `pipeline_runs` para cada fallo); `forecast_from_here` con HTTP y Open-Meteo falsos. El orden de los pasos y la política de entrenamiento, en los tests de `PipelineService` |
| API | Contrato de cada endpoint con `TestClient` sobre *fakes*: respuestas, cuerpo de error y `request_id`, validaciones 422, token de `/pipeline/run`, robustez ante fallos de Open-Meteo, IA y BD |
| Dashboard | Las dos vistas con `AppTest` de Streamlit contra la API real en el mismo proceso (sobre *fakes*) o con la API caída; el cliente HTTP contra la app real; que el dashboard no importa nada salvo los contratos |
| Scripts, workflows y documentación | `smoke_test.py` y `forecast_ran_today.py` sin red; el workflow diario (horarios y reintento de las 08:00); Docker y `render.yaml` con los mismos comandos; versión y tag; el diagrama de `ARCHITECTURE.md` |
| **Integración** (`-m integration`) | Pipeline completo `ingest → train → forecast` con los CLIs reales sobre la muestra real (`tests/test_integration.py`); validación de la muestra; llamadas reales a Open-Meteo y NVIDIA |

Los tests de integración de Open-Meteo y NVIDIA necesitan red (y `NVIDIA_API_KEY` el segundo, que se salta si no
está). El del pipeline completo no usa red: sustituye Open-Meteo por un cliente falso y usa el mock de IA, y adapta la
partición temporal a la muestra (train abril-octubre de 2025, validación noviembre-diciembre, test 2026). Con solo siete
meses de entrenamiento no comprueba qué modelo gana, sino que el pipeline funciona y produce 24 predicciones plausibles.

**CI** ([`.github/workflows/ci.yml`](.github/workflows/ci.yml), en cada push a `main` y en cada PR; estado en la
insignia de arriba): Python 3.12, `AI_PROVIDER=mock`, sin claves. Tres jobs:

- `tests`: `pytest -m "not integration"` con un umbral de cobertura del 80 % (`--cov-fail-under=80`).
- `postgres`: los tests de contrato de los repositorios y del motor de BD contra un Postgres real (servicio del job),
  los mismos que corren sobre SQLite.
- `integration`: el pipeline completo y la validación sobre la muestra versionada, sin red.

Las llamadas reales a Open-Meteo y NVIDIA solo se prueban en local.

## Limitaciones conocidas

### Despliegue en planes gratuitos

- **Render duerme el servicio** tras 15 min sin tráfico: la primera petición tarda ~1 min (el smoke test y el workflow
  diario esperan hasta 5 min). El dashboard despierta la API antes de leer: espera hasta 90 s con el aviso
  *Waking up the API…* (antes leía con 10 s y la primera visita fallaba con *did not answer in time*).
- **Open-Meteo limita por IP** y las IP de salida de Render son compartidas: a ratos responde 429 (el cliente ya no
  espera el `Retry-After`). A veces se agota la **cuota diaria** de esa IP (visto el 2026-12-09). Por eso (paso 6.0) el dashboard y el smoke
  test solo leen la previsión guardada, y (paso 6.0b) si Open-Meteo falla la previsión se hace con el **tiempo
  observado una semana antes**: menos fiable, marcada con `weather_source: "fallback"`, un aviso naranja en el
  dashboard y una frase en la explicación. La ejecución diaria se reintenta a las 08:00 UTC si la de las 05:00 falló o
  usó ese tiempo de respaldo; la previsión más nueva sustituye a la anterior. Si el reintento también usa el respaldo,
  se puede pedir el tiempo **desde otra IP** (paso 6.0c) y rehacer la previsión en el despliegue:

  ```bash
  export PIPELINE_TOKEN=...   # el mismo valor que el secreto de GitHub; solo en esta shell (PowerShell: $env:PIPELINE_TOKEN = "...")
  python -m energy_forecast.cli.forecast_from_here https://energy-forecast-api-6n6k.onrender.com
  ```

  La previsión nueva sale con `weather_source: "provided"` y sustituye a la de respaldo en el dashboard.
- **Datos persistentes en Neon** (Postgres gratuito): previsiones, ejecuciones y datos nuevos sobreviven a reinicios y
  a que el servicio se duerma. El modelo vive en el disco efímero y se reentrena en cada despliegue (versión nueva).

### Mayor error a mediodía (autoconsumo solar y radiación agregada)

El MAE por hora del modelo final (`mae_by_hour` en `reports/metrics.json`) no es uniforme: es mínimo de madrugada
y máximo a mediodía. Valores en test (2026) con el HGB entrenado en 2019-2025:

| Hora local | MAE (MW) | Demanda media (MW) | MAPE | Sesgo medio (MW) |
|---|---|---|---|---|
| 4:00 | 360 | 22.713 | 1,60 % | −20 |
| 13:00 | 929 | 29.443 | 3,24 % | +112 |
| 21:00 | 670 | 32.588 | 2,04 % | −236 |

No se debe a la escala: a las 21:00 la demanda es mayor y el error menor, y el MAPE también es máximo a mediodía.
La causa más probable es el **autoconsumo solar**. La demanda de red no incluye la energía que producen y consumen
las placas de los tejados, así que con sol la demanda de mediodía baja. Las grandes plantas fotovoltaicas no
influyen en la demanda, porque vierten a la red. Hay dos efectos:

- **Tendencia (sesgo).** Cada año hay más autoconsumo y el pico de mediodía se aplana. La relación entre la demanda
  media de las 13:00 y la de las 4:00 baja de 1,42 en 2019 a 1,30 en 2026. El modelo aprende de años con menos
  autoconsumo y en 2026 sobreestima el mediodía (+112 MW a las 13:00). Es un efecto pequeño frente al MAE.
- **Nubosidad (varianza), lo que más pesa.** En las horas de 11:00 a 15:00 el MAE es de 1.047 MW con la radiación
  más baja (tercil inferior) y de 709 MW con la más alta. La meteorología de `dsia-dataset` es la **media
  ponderada por población de 5 ciudades** (Madrid 0,30, Barcelona 0,25, Valencia, Sevilla y Bilbao 0,15).
  Esta ponderación es adecuada para la temperatura (calefacción y aire acondicionado siguen a la población),
  pero no para la radiación:
  - los pesos no reflejan dónde está instalado el autoconsumo: el sur y el este pesan poco;
  - una media no distingue entre nubes en el sur y nubes en el norte;
  - zonas como Murcia, Aragón, las dos Castillas o Extremadura no están representadas.

Además, el modelo se **evalúa con la radiación observada**, pero en producción **predice con la radiación
prevista** por Open-Meteo, y la nubosidad es de lo más difícil de prever. Por eso el error real de mediodía
será mayor que el de la tabla.

También hay sesgo negativo en las rampas de la mañana (8:00) y de la tarde (19:00-21:00): el modelo se queda
corto cuando la demanda sube deprisa.

### El día siguiente a un festivo

`is_holiday` describe la hora que se predice, pero los retardos de 24 h y 168 h pueden caer en un festivo o un
puente y traer su demanda baja a un día laborable. El 9 de diciembre de 2026, tras el puente del 7 y el festivo del 8,
el modelo previó 30,5 GW a las 09:00 y hubo 36,6 GW; en esas 19 horas el MAE real fue de 2.789 MW, 4,4 veces el de
test. La vista *Operations* lo muestra (MAE real frente al de test), que es para lo que está.

## Mejoras posibles

Del producto:

- **Horizonte de ~48 h**, para que la ejecución de la mañana cubra también el día siguiente y sirva para pujar en el
  mercado diario (cierra a las 12:00 del día anterior). Requiere lags de al menos 48 h o un modelo por tramo de
  horizonte, y cambia el contrato de la previsión y el dashboard.

Del modelo, a partir de las limitaciones anteriores:

- **Radiación por ciudad como features separadas** (`shortwave_radiation_sevilla`, `_madrid`…) en lugar de la media
  ponderada, para que el modelo aprenda qué zonas importan. Requiere ampliar el contrato del CSV de `dsia-dataset`
  y que el cliente de previsión meteorológica pida cada ciudad.
- **Pesos de la radiación según la potencia de autoconsumo instalada** por comunidad en lugar de la población.
  Es más sencillo que la opción anterior, pero también cambia `dsia-dataset`.
- **Más puntos meteorológicos** en zonas solares sin cubrir (Murcia, Zaragoza, Badajoz, Toledo…).
- **Saber si el día de cada retardo era festivo** (`lag_24_is_holiday`, `lag_168_is_holiday`), para que el modelo no
  copie la demanda de un festivo en el día laborable siguiente (ver "El día siguiente a un festivo").
- **Una feature de tendencia** (año o días desde el inicio), o **más peso a los años recientes** al entrenar
  (`sample_weight`), para recoger el aumento progresivo del autoconsumo.

Antes de cambiar el contrato del dataset, conviene medir cada mejora en un experimento aparte, comparando el MAE de
mediodía (`mae_by_hour`) con el modelo actual.
