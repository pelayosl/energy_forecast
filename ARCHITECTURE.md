# Arquitectura — Previsión de demanda eléctrica en España a 24 h

Complementa al [README](README.md): describe cómo está organizado el sistema y los contratos de datos entre sus piezas.
El modelo, el borde IA, la ejecución y los tests se explican en el README.

Las piezas marcadas como **(P. III)** se añaden en el Proyecto III sin cambiar el núcleo.

---

## 1. Vista de sistema

### 1.1 Diagrama

El sistema convierte datos abiertos de demanda y meteorología en una **previsión horaria de la demanda de España para
las próximas 24 h**, explicada en lenguaje natural, que se publica cada mañana sin intervención manual. Línea continua:
flujo de datos; discontinua: control, monitorización y caminos de error. Colores: azul, datos guardados;
gris, sistemas externos; rojo, rechazos; naranja, control. Imagen exportada:
[`docs/arquitectura_sistema.svg`](docs/arquitectura_sistema.svg) (y en
[PNG](docs/arquitectura_sistema.png)), generada con
`npx -y @mermaid-js/mermaid-cli@11 -i docs/arquitectura_sistema.mmd -o docs/arquitectura_sistema.svg -b white` (y
`-o docs/arquitectura_sistema.png -s 2` para el PNG). `docs/arquitectura_sistema.mmd` es este mismo bloque (un test
comprueba que no se separan).

```mermaid
flowchart TB
    subgraph FUENTES["Fuentes de datos (externas)"]
        EC["Energy-Charts<br/>demanda horaria real de España"]
        OMA["Open-Meteo archive<br/>tiempo observado en 5 ciudades"]
    end
    DS["dsia-dataset · cada día 04:00 UTC<br/>une demanda y tiempo por hora,<br/>marca festivos e interpolaciones"]
    RAW[("Raw / Bronze<br/>energy_weather_es_hourly.csv<br/>release dataset-latest de GitHub<br/>(historia completa, se sustituye cada día)")]

    subgraph REPO["energy_forecast (este repositorio)"]
        PIP{{"PipelineService (dentro de la API)<br/>ingest → train si falta → forecast,<br/>una ejecución a la vez, para en el primer fallo"}}
        ING["Ingesta · IngestionService<br/>descarga el CSV completo por HTTPS"]
        VAL["Validación y calidad · validator<br/>contrato de columnas, tipos, UTC,<br/>duplicados, rangos de demanda y tiempo"]
        QUA[("Cuarentena · rejected_observations<br/>fila original + motivo + run_id")]
        REP["Reprocesamiento<br/>se corrige en origen; la siguiente<br/>ingesta idempotente la recoge"]
        SIL[("Silver · observations<br/>una fila por hora UTC (upsert)")]
        FEA["Gold · features<br/>retardos ≥ 24 h, medias móviles,<br/>calendario, festivos, tiempo"]
        TRA["Entrenamiento · TrainingService<br/>naive, ridge y HGB; elige el mejor<br/>en validación, mide en test"]
        MOD[("Modelo<br/>model.joblib + metrics.json")]
        MOT["Motor de decisión · ForecastService<br/>24 predicciones + resumen: pico, valle,<br/>cambio frente a la semana anterior"]
        GLD[("Gold · predictions, forecasts,<br/>forecast_summaries, forecast_weather_sources<br/>Postgres en Neon")]
        API["Serving · API FastAPI en Render<br/>GET /forecast/latest, /history, /metrics,<br/>/model, /health, /pipeline/status<br/>POST /forecast, /explain, /pipeline/run"]
        DSH["Dashboard Streamlit en Render<br/>previsión, real frente a previsto,<br/>vista de operación"]
    end

    OMF["Open-Meteo forecast<br/>tiempo previsto de las 24 h<br/>(si falla: el observado hace 7 días)"]
    LLM["NVIDIA API Catalog (LLM)<br/>redacta la explicación del resumen<br/>(si falla: texto mock)"]
    USR["Usuario de negocio<br/>operador de red, comercializadora:<br/>ajusta reserva, rampas<br/>y compras intradiarias del día"]

    ORQ{{"Orquestador<br/>GitHub Actions daily-pipeline 05:00 UTC<br/>+ reintento 08:00; despierta la API<br/>y lanza la ejecución con un token"}}
    MON{{"Monitorización<br/>pipeline_runs y /pipeline/status, /health,<br/>MAE real y drift en /metrics,<br/>smoke test, logs con request_id"}}

    EC --> DS
    OMA --> DS
    DS -- "publica" --> RAW
    RAW -- "CSV" --> ING
    ING --> VAL
    VAL -- "filas válidas" --> SIL
    VAL -. "filas rechazadas" .-> QUA
    QUA -.-> REP
    REP -. "re-ingesta" .-> ING
    SIL --> FEA
    FEA --> TRA
    TRA --> MOD
    FEA --> MOT
    MOD --> MOT
    OMF -- "tiempo previsto" --> MOT
    MOT -- "resumen" --> LLM
    LLM -- "explicación" --> MOT
    MOT --> GLD
    GLD --> API
    SIL -- "demanda real" --> API
    MOD -- "versión y métricas" --> API
    API -- "HTTP" --> DSH
    DSH --> USR

    ORQ -. "POST /pipeline/run" .-> PIP
    PIP -.-> ING
    PIP -.-> TRA
    PIP -.-> MOT
    MON -.-> ING
    MON -.-> VAL
    MON -.-> MOT
    MON -.-> API

    classDef store fill:#e8f1fb,stroke:#3b6ea8
    classDef ext fill:#f2f2f2,stroke:#888
    classDef ctrl fill:#fff4e0,stroke:#c98a1b,stroke-dasharray:4 3
    classDef err fill:#fdecea,stroke:#b3423a
    class RAW,QUA,SIL,MOD,GLD store
    class EC,OMA,DS,OMF,LLM ext
    class ORQ,MON,PIP ctrl
    class QUA,REP err
```

### 1.2 Qué hace cada componente

Ningún componente es *streaming*: los datos llegan una vez al día y la previsión sirve para planificar el día en curso
(reserva, rampas, ajustes en los intradiarios), no para reaccionar al minuto. **Batch** = lo lanza el orquestador o el despliegue; **petición** = se
ejecuta al llegar una petición HTTP.

| Componente | Qué hace para el problema | Modo | Almacena | Transforma | Lógica de negocio | Controla | Consume resultados |
|---|---|---|---|---|---|---|---|
| Energy-Charts, Open-Meteo archive | Demanda real y tiempo observado: la historia de la que aprende el modelo | — | ✓ (suyo) | | | | |
| `dsia-dataset` (repo aparte) | Une ambas fuentes en una fila por hora y publica el CSV a las 04:00 UTC | Batch | ✓ (release) | ✓ | | | |
| Raw / Bronze: CSV `dataset-latest` | Datos originales tal como los publica la fuente: la historia completa desde 2019, sustituida cada día por la versión nueva | — | ✓ | | | | |
| Ingesta (`IngestionService`) | Lee el CSV completo y registra la ejecución | Batch | | | | | |
| Validación (`domain/validator.py`) | Aplica el contrato de [§4.1](#41-entrada-csv-de-dsia-dataset): tipos, UTC, duplicados, rangos | Batch | | ✓ | ✓ (reglas de calidad) | | |
| Cuarentena (`rejected_observations`) | Guarda cada fila rechazada con su motivo, sin perderla | Batch | ✓ | | | | |
| Silver (`observations`) | Serie horaria limpia y tipada: la fuente de verdad tras la ingesta | — | ✓ | | | | |
| Gold: *features* (`domain/features.py`) | Convierte la serie en variables que el modelo entiende (retardos, calendario, tiempo) | Batch y petición | | ✓ | ✓ | | |
| Entrenamiento (`TrainingService`) | Compara modelos con partición temporal y guarda el mejor y sus métricas | Batch | ✓ (modelo) | ✓ | ✓ | | |
| Open-Meteo forecast | Tiempo previsto para las 24 h que se predicen | Batch | | | | | |
| Motor de decisión (`ForecastService`) | Predice las 24 h, calcula pico, valle y cambio semanal, pide la explicación y lo guarda todo junto | Batch y petición (`POST /forecast`) | | ✓ | ✓ | | |
| LLM (NVIDIA, mock de respaldo) | Redacta en lenguaje natural el resumen ya calculado; nunca calcula cifras | Batch y petición (`/explain`) | | | | | ✓ |
| Gold: previsiones (`predictions`, `forecasts`, …) | Historial de todas las previsiones, para servirlas y medir su error real | — | ✓ | | | | |
| API FastAPI | Sirve previsión, histórico, métricas y estado; recibe la ejecución programada | Petición | | | | | ✓ |
| Dashboard Streamlit | Muestra la previsión, su explicación, el error real y el estado del sistema | Petición | | | | | ✓ |
| Usuario de negocio | Ajusta reserva, rampas y compras intradiarias del día con la previsión | — | | | ✓ (decide) | | ✓ |
| Orquestador (GitHub Actions) | Despierta la API y lanza la ejecución diaria con un token; la repite a las 08:00 si hace falta | Batch | | | | ✓ | |
| `PipelineService` (en la API) | Ordena los pasos, entrena solo si falta el modelo, una ejecución a la vez, para en el primer fallo | Batch | | | | ✓ | |
| Despliegue (Render build) | Ingiere y entrena al desplegar (`bootstrap_data`), para que la API arranque con modelo | Batch | | | | ✓ | |
| Monitorización (`pipeline_runs`, `/health`, `/metrics`, smoke test) | Registra cada ejecución, mide el error real y la deriva, avisa si algo falla | Batch y petición | ✓ (`pipeline_runs`) | | | | ✓ |

### 1.3 Flujos

**Flujo de datos.** Energy-Charts y Open-Meteo *archive* → `dsia-dataset` publica el CSV horario (Raw/Bronze, un
*asset* de la release `dataset-latest` con toda la historia, que se sustituye cada día) → la ingesta lo descarga entero → la validación separa filas válidas y
rechazadas → las válidas se escriben en `observations` (Silver) con un *upsert* por `time_utc`, y las rechazadas en
`rejected_observations` con su motivo → a partir de Silver se calculan las *features* (Gold) para entrenar y para
predecir → el modelo predice las 24 h con el tiempo previsto por Open-Meteo → predicciones, resumen y explicación se
guardan juntos en Postgres (Gold) → la API los sirve y el dashboard los muestra junto a la demanda real.

**Flujo de control.** `dsia-dataset` publica a las 04:00 UTC. A las 05:00 UTC GitHub Actions (`daily-pipeline`)
despierta la API y llama a `POST /pipeline/run` con un token; `PipelineService` ejecuta `ingest` → `train` (solo si no
hay modelo) → `forecast` de uno en uno (un candado impide dos ejecuciones a la vez) y para en el primer fallo,
devolviendo el error de ese paso. Cada paso queda en `pipeline_runs` con su estado. Errores y reintentos: el cliente de
Open-Meteo reintenta con *backoff*; si aun así falla, la previsión usa el tiempo observado una semana antes (paso 6.0b);
si el LLM falla, el texto mock; a las 08:00 UTC el workflow se repite si ese día no hay una previsión correcta o la
última usó ese tiempo de respaldo, y el operador puede rehacerla con el tiempo pedido desde otra IP (paso 6.0c). Todo es
**idempotente**: la ingesta reescribe las mismas horas, la cuarentena solo añade y cada previsión se añade sin borrar
las anteriores (la más nueva es la que se sirve), así que repetir una ejecución fallida es seguro. Monitorización:
`/pipeline/status` y `/health` (modelo, BD, última ejecución, proveedor IA, deriva), `/metrics` (MAE real frente al de
test y deriva si lo supera 1,5 veces), el workflow `smoke` y logs con `request_id`.

**Flujo de negocio.** Cada mañana el usuario abre el dashboard y ve la demanda prevista hora a hora para las 24 h
siguientes a la última hora publicada (en la práctica, el día en curso), el pico y el valle, cuánto cambia frente a la
misma franja de la semana anterior y un texto que lo explica (festivo, temperatura, fin de semana). Con eso un
operador ajusta la reserva y se prepara para las rampas de mañana y tarde, y una comercializadora corrige en los
intradiarios lo que compró el día anterior; un error menor se traduce en menos desvíos que pagar en los mercados de
ajuste. Pujar en el mercado diario de mañana necesitaría un horizonte de unas 48 h (mejora posible del README). El
error real (MAE de las horas ya conocidas) y el aviso de deriva le dicen cuánto fiarse de la previsión de hoy.

### 1.4 ETL frente a ELT

Es **ETL**: se valida y se tipa **antes** de cargar en la base de datos, y las *features* se calculan en Python, no en
SQL. Motivos:

- **Calidad antes de la carga.** Una fila mal formada (hora duplicada, demanda fuera de rango) no debe llegar nunca a
  la serie de la que aprende el modelo; validar antes de cargar mantiene `observations` limpia por construcción y
  las rechazadas quedan en cuarentena con su fila original, que es lo que ELT conservaría en bruto.
- **El crudo está fuera y se puede regenerar.** La release de `dsia-dataset` es la capa Raw: cada día publica la
  historia completa desde 2019 y la puede reconstruir desde las fuentes (`build_dataset`), así que no hace falta
  copiarla a la base de datos para re-transformarla. Lo que no se guarda es **la versión exacta** que leyó cada
  ingesta (el *asset* se sustituye): si la fuente corrige un dato antiguo, solo queda el valor nuevo. Para esta
  previsión basta, porque las filas rechazadas sí se guardan tal cual en la cuarentena; si hiciera falta auditar
  cada versión, se publicarían *assets* con fecha o se guardaría un *hash* del CSV en `pipeline_runs`.
- **Volumen pequeño.** Unas 70.000 filas horarias (~7 MB): la transformación cabe en memoria en segundos, y la base de
  datos (SQLite en local, Postgres gratuito en Neon) no es un *warehouse* donde convenga transformar con SQL.
- **Una sola implementación de las *features*.** El entrenamiento y la previsión usan las mismas funciones del dominio
  (`build_training_frame`, `build_inference_frame`); en SQL habría dos versiones que mantener iguales.

ELT tendría sentido con varias fuentes grandes que se quisieran reanalizar con SQL en un *warehouse*; aquí sería
más infraestructura sin beneficio.

### 1.5 Notas

- `dsia-dataset` es un productor externo: solo se consume su CSV, nunca se importa su código.
- El CSV solo se lee en la ingesta. Después, la **base de datos es la fuente de verdad**.
- El dashboard solo habla HTTP con la API; nunca accede a la BD ni al CSV. Lo hace a través de
  `dashboard/api_client.py` (`API_URL`, *timeouts*, cuerpo de error → `ApiError` con su `request_id`; antes de leer,
  `wake()` da hasta 90 s a una API que Render ha dormido), que devuelve
  los mismos contratos Pydantic de la API (`domain.models`, `api.schemas`); un test comprueba que el dashboard no
  importa nada más del paquete (ni BD ni servicios).
- La orquestación `ingest` → `train` (si hace falta) → `forecast` es un servicio, `PipelineService`
  ([`services/pipeline.py`](energy_forecast/services/pipeline.py)): orden, política de entrenamiento y parada en el
  primer fallo (relanza el error original del paso). La usan los CLIs `pipeline` y `bootstrap_data` (sin `forecast`)
  y `POST /pipeline/run`; en local, `scripts/run_pipeline.sh` lanza el CLI desde cron.
- Escalabilidad: el cuello de botella es el plan gratuito (Render duerme el servicio, Open-Meteo limita por IP), no
  el diseño. El código no depende de dónde corre: el mismo corre en Render y en Docker, y la BD cambia con
  `DATABASE_URL`.

---

## 2. Vista por capas

```text
 Dashboard (P. III)
      │ HTTP
      ▼
 ┌────────────────────┐        ┌─────────────────────────────────────┐
 │ Interfaz           │───────►│               DOMINIO               │
 │ CLIs · API (P. III)│        │                                     │
 └─────────┬──────────┘        │ Contratos: schema, modelos Pydantic,│
           ▼                   │   excepciones                       │
 ┌────────────────────┐        │ Lógica pura: validator, features,   │
 │ Servicios          │───────►│   modeling, predictor, evaluation,  │
 └─────────┬──────────┘        │   summary                           │
           ▼                   │                                     │
 ┌────────────────────┐        │ (no depende de nada)                │
 │ Infraestructura    │───────►│                                     │
 └─────────┬──────────┘        └─────────────────────────────────────┘
           ▼
   BD · CSV · Open-Meteo · NVIDIA API · fichero del modelo
```

| Capa | Contiene | Responsabilidad | No puede |
|---|---|---|---|
| **Interfaz** | CLIs `ingest`, `train`, `forecast`, `pipeline`, `bootstrap_data`; rutas FastAPI (P. III) | Validar argumentos/peticiones, llamar a un servicio, elegir exit code o código HTTP, escribir informes | Lógica de negocio, leer CSV, SQL |
| **Servicios** | `IngestionService`, `TrainingService`, `ForecastService`; `MonitoringService`, `PipelineService` (P. III) | Orquestar: pedir datos a la infraestructura, pasarlos al dominio y guardar resultados | Conocer HTTP o detalles de la BD (usa `Protocol`) |
| **Dominio** | Contratos y lógica pura | Transformar DataFrame → DataFrame / número / modelo | Cualquier I/O |
| **Infraestructura** | Adaptadores de I/O detrás de un `Protocol` | Leer y escribir en BD, disco y red | Decisiones de negocio |

`bootstrap.py` compone el sistema: elige las implementaciones concretas a partir de `Settings` (`.env`).

### Adaptadores de infraestructura

| `Protocol` | Implementación real | Fake para tests | Usado por |
|---|---|---|---|
| `DatasetSource` | `CsvDatasetSource` (ruta o URL en `DATASET_PATH`) | DataFrame en memoria | Ingesta |
| `ObservationRepository` | `SqlObservationRepository` | `InMemoryObservationRepository` | Ingesta, entrenamiento, previsión, monitorización |
| `PredictionRepository` | `SqlPredictionRepository` | `InMemoryPredictionRepository` | Previsión, monitorización |
| `WeatherForecastClient` | `OpenMeteoForecastClient` | `FakeWeatherForecastClient` | Previsión |
| `AIClient` | `NvidiaClient` | `MockClient` (por defecto) | Previsión (explicación) |
| `ModelStore` | `JoblibModelStore` | Modelo pequeño en fixture | Entrenamiento, previsión |

---

## 3. Casos de uso

### Ingesta

```text
CLI ingest
  └─► IngestionService.run()
        ├─► DatasetSource.read()                    lee el CSV de dsia-dataset
        ├─► validate(df)                            contrato de entrada (§4.1)
        ├─► RejectedObservationRepository.save()    cuarentena: filas rechazadas → rejected_observations
        └─► ObservationRepository.upsert(df)        escribe en observations (idempotente)
```

**Cuarentena** (paso 4.4): las filas que la validación rechaza (`time_utc` inválido o repetido, indicador que no es
0/1) se guardan tal como llegaron, con su `rejection_reason` y el `run_id` de la ingesta, **antes** de escribir las
válidas: si la cuarentena no se puede guardar, la ingesta falla sin cambiar `observations`. Los valores fuera de rango
no se rechazan (la fila se queda con `NULL`, §4.1). **Reprocesar = volver a ingerir**: se corrige el CSV en
dsia-dataset y se lanza otra ingesta; el *upsert* es idempotente y las filas que sigan mal vuelven a la cuarentena con
el nuevo `run_id`. La tabla solo crece (decisión del usuario): cada ingesta conserva sus filas rechazadas, también
una que falle después de validar (esas filas sí las rechazó; `rows_rejected` lo refleja). Con el CSV
real no se rechaza ninguna fila (69 198 de 69 198 válidas).

### Entrenamiento

```text
CLI train
  └─► TrainingService.train(tune=False)
        ├─► ObservationRepository.range()           todas las observaciones
        ├─► build_training_frame(...)               mismo código de features que la previsión
        ├─► temporal_split + fit + evaluate         MAE, MAPE, RMSE
        └─► ModelStore.save(model, name, metrics)   model.joblib + reports/metrics.json
```

### Previsión a 24 h con explicación

```text
CLI forecast  (P. III: también POST /forecast)
  └─► ForecastService.forecast(origin, explain=True)
        ├─► ModelStore.load()                       primero: sin modelo falla antes de llamar a la red
        ├─► ObservationRepository.last_hours(336)   MIN_HISTORY_HOURS
        ├─► check_history(history, origin)          antes de la red: sin histórico, 422 (no un fallo de Open-Meteo)
        ├─► WeatherForecastClient.next_hours(origin) origen fuera de su ventana → 422 sin petición
        │     (con `weather` enviado en /pipeline/run, paso 6.0c: weather_for_origin, sin llamar a Open-Meteo)
        │     └─ si falla (cuota, caída, timeout): weather_from_last_week(history)   tiempo observado 168 h antes
        │        (paso 6.0b, weather_source="fallback"); si ese también falta, el error de Open-Meteo (502/504)
        ├─► build_inference_frame(history, weather)
        ├─► predict_forecast(model, features)       → Forecast
        ├─► summarize_forecast(...)                 → ForecastSummary
        ├─► AIClient.explain(summary)               mock | nvidia; si falla, mock-fallback
        └─► PredictionRepository.save(forecast, summary)   una sola vez, tras explicar
```

---

## 4. Contratos de datos

### 4.1 Entrada: CSV de `dsia-dataset`

Definido en [`domain/schema.py`](energy_forecast/domain/schema.py) y comprobado por `domain/validator.py`.
Si el fichero no existe o el schema es inválido, `ingest` termina con exit code `2`.

| Columna | Tipo | Notas |
|---|---|---|
| `time_utc` | datetime UTC | Una fila por hora, en punto (`off_hour_time_utc` si no), sin duplicados |
| `time_local` | datetime | `Europe/Madrid` |
| `load_mw` | float | Objetivo. Rango válido `15.000–50.000`; NaN permitido (apagón) |
| `temperature_2m` | float | °C, `-20–50` |
| `relative_humidity_2m` | float | %, `0–100` |
| `wind_speed_10m`, `shortwave_radiation`, `precipitation` | float | ≥ 0 |
| `is_holiday`, `covid_flag`, `load_interpolated`, `weather_interpolated` | int (0/1) | Indicadores |

Las filas con `load_mw` NaN o fuera de rango se guardan (sirven para los lags) pero no se usan como objetivo.

### 4.2 Salida: previsión (`Forecast`)

Modelo Pydantic inmutable en [`domain/models.py`](energy_forecast/domain/models.py). Es la forma de
`reports/forecast_<origen>.json` y de las respuestas de `POST /forecast` y `GET /forecast/latest`.

| Campo | Tipo | Notas |
|---|---|---|
| `origin` | datetime UTC | Última hora con demanda real conocida |
| `predictions` | 24 × `{time_utc, predicted_mw}` | Horas UTC consecutivas desde `origin + 1 h`; `predicted_mw ≥ 0` |
| `model_version` | str | p. ej. `hgb-20261112T001643Z` |
| `explanation` | str \| null | `null` con `--no-explain` |
| `provider` | `mock` \| `nvidia` \| `mock-fallback` \| null | |
| `ai_model` | str \| null | `null` con el mock |
| `weather_source` | `open-meteo` \| `fallback` \| `provided` \| null | De dónde salió el tiempo. `fallback` (paso 6.0b): Open-Meteo falló y se usó el tiempo observado una semana antes. `provided` (paso 6.0c): previsión de Open-Meteo enviada por el operador en `POST /pipeline/run`. `null` solo en previsiones guardadas antes de 6.0b |

**Petición de `/forecast`** (`ForecastRequest` en [`api/schemas.py`](energy_forecast/api/schemas.py)):
`{"origin": datetime | null, "explain": bool}`, ambos opcionales (sin cuerpo = valores por defecto). Mismas
reglas que el CLI: `origin` sin zona horaria es UTC, se convierte a UTC y debe caer en punto en UTC; `null` = última
hora con demanda en la BD. Campos desconocidos → 422 (una errata como `explian` no se ignora en silencio).
**`/health`** ([`services/health.py`](energy_forecast/services/health.py)) responde **siempre 200** (un servicio
`degraded` sigue sirviendo y Render no debe reiniciarlo): `{status: ok|degraded, version, ts, checks: {model, database,
last_pipeline_run, ai_provider, drift}}`, cada comprobación `{status, detail}`; `status` es `degraded` si alguna lo es. Solo
estado conocido y barato: nunca llama a Open-Meteo ni al proveedor de IA. `detail` es un texto fijo corto (como mucho
el tipo de excepción), nunca un mensaje con rutas; la causa de un fallo inesperado va al log.

| Comprobación | `degraded` si |
|---|---|
| `model` | No hay `model.joblib` o no se puede cargar («run train»; con la caché del 2.1 cuesta ~2 ms) |
| `database` | No se puede leer (no existe, aún no tiene tablas o `DATABASE_URL` no vale) o no hay observaciones («run ingest»). `/health` usa un motor de **solo lectura**: no crea el fichero, la carpeta ni el esquema |
| `last_pipeline_run` | Nunca se ejecutó; la última ejecución de algún tipo falló; alguna lleva más de 2 h en `running` (proceso matado); o la más reciente de cualquier tipo tiene más de 36 h (decisiones del usuario, paso 2.3) |
| `ai_provider` | La última llamada a la IA **de este proceso** (de `/forecast` o `/explain`) falló. Sin llamadas desde el arranque: `ok`. Lo registra un `AIStatusRecorder` en memoria que envuelve al cliente de IA ([`infrastructure/ai_status.py`](energy_forecast/infrastructure/ai_status.py)); se pierde al reiniciar |
| `drift` | `/metrics` de los últimos 7 días marca `drift: true` (ver abajo). Sin MAE de test o con menos de 24 horas verificadas: `ok` («not enough data»). Cuenta para el `status` global (decisión del usuario, paso 2.4) |

**Endpoints de lectura** ([`services/queries.py`](energy_forecast/services/queries.py), `ForecastQueryService`):
no escriben ni llaman a servicios externos, así que siguen funcionando con Open-Meteo o el proveedor de IA caídos.

| Endpoint | Respuesta | Errores |
|---|---|---|
| `GET /forecast/latest` | `Forecast` de la última ejecución guardada, con la explicación que se le dio | 404 `forecast_not_found` si aún no hay ninguna |
| `GET /history?start&end` | `History`: `{start, end, hours: [{time_utc, load_mw, predicted_mw}]}` | 422 si `start > end` o la ventana supera 31 días |
| `GET /model` | `TrainingResult` del modelo guardado (versión, métricas de test, MAE por hora, periodos, *features*) | 503 `model_unavailable` |
| `GET /metrics?days=7` | `LiveMetrics`: error en vivo de las previsiones guardadas frente a la demanda real (ver abajo) | 422 si `days` no es un entero entre 1 y 90 |
| `GET /pipeline/status?kind&limit=20` | `PipelineStatus`: última ejecución de cada tipo y las últimas ejecuciones (ver abajo) | 422 si `kind` no es `ingest`/`train`/`forecast` o `limit` no está entre 1 y 100 |
| `POST /pipeline/run` + `Authorization: Bearer <PIPELINE_TOKEN>` | `PipelineRunResponse` (ver abajo) | 401 `unauthorized` · 409 `pipeline_running` · 503 `pipeline_run_disabled` · los errores del paso que falle |

**`/metrics`** ([`services/monitoring.py`](energy_forecast/services/monitoring.py), cálculo puro en
[`domain/monitoring.py`](energy_forecast/domain/monitoring.py)). Respuesta `{start, end, days, verified_hours,
metrics: {mae, rmse, mape} | null, mae_by_hour: {hora local: MAE} | null, test_mae_mw | null, mae_ratio | null,
model_versions, current_model_verified_hours, current_model_mae_mw | null, drift | null}`. **`drift`** (regla
`is_drift` en el dominio, paso 2.4): `true` si el MAE en vivo supera 1,5 × el MAE de test, en la misma ventana de la
respuesta pero **solo con las horas que predijo el modelo actual** (`current_model_*`): tras un reentrenamiento, las
horas del modelo anterior no se comparan con el MAE de test del nuevo. `null` sin MAE de test o con menos de 24 de esas
horas, porque con pocas el MAE es ruidoso (decisiones del usuario). `mae_ratio` sigue usando todas las horas
verificadas, así que justo tras reentrenar puede mostrar un ratio alto junto a `drift: null`. Con la ventana por defecto
(7 días) coincide con la comprobación `drift` de `/health`. La ventana son `days` días completos (`days` × 24 horas) que terminan en la última hora con demanda
conocida: las posteriores aún no se pueden verificar. Una hora está **verificada** si tiene predicción guardada y
demanda real conocida; si varias ejecuciones la predijeron, cuenta la más reciente, con la misma regla que `/history`
(`latest_prediction_per_hour`), así que el dashboard dibuja exactamente las predicciones cuyo error se calcula y una
re-ejecución no cuenta dos veces. Sin horas verificadas responde 200 con `verified_hours: 0` y `metrics`,
`mae_by_hour` y `mae_ratio` a `null` (no es un error). `test_mae_mw` es el MAE de test del modelo guardado y
`mae_ratio` = MAE en vivo / MAE de test; sin modelo ambos son `null`, pero el resto funciona: vigilar previsiones
pasadas no depende del modelo actual. `model_versions` lista los modelos de las horas verificadas, del más antiguo
al más reciente: tras un reentrenamiento la ventana puede mezclar varios. Un MAE de test guardado que no sea un número
finito ≥ 0 se trata como desconocido (`null`). El MAE en vivo suele ser algo mayor que el de test porque usa el
tiempo **previsto** y no el observado (primera medida local: 740 MW frente a 640 MW, ratio 1,16, con 72 horas).

**`/pipeline/status`** (`MonitoringService.pipeline_status`, lee `pipeline_runs`). Respuesta `{last: {ingest, train,
forecast}, runs: [PipelineRun]}` con `PipelineRun = {run_id, kind, status, started_at, finished_at, rows,
rows_rejected, error}`; `rows_rejected` son las filas que esa ingesta mandó a la cuarentena (de
`rejected_observations`; 0 en entrenamientos, previsiones e ingestas anteriores al paso 4.4).
`last` tiene la ejecución más reciente de cada tipo, sea cual sea su estado (`null` si nunca se ejecutó) y no le
afecta el filtro `kind`; `runs` son las `limit` más recientes (del tipo `kind`, si se da), de la más nueva a la más
antigua por `started_at` (los empates, sin orden). Una ejecución en curso sale con `status: running` y
`finished_at: null`; una fallida, con `error` = **solo el tipo de excepción** (p. ej. `FileNotFoundError`): el mensaje
puede llevar rutas locales o detalles internos y el endpoint no tiene autenticación, así que el texto completo
(`<Tipo>: <mensaje>`) se queda en `pipeline_runs` y en los logs, que citan el mismo `run_id`. Sin ejecuciones responde 200 con `null` y lista vacía. No llama a servicios externos. `POST /explain` **no**
se registra como ejecución (decisión del usuario en el paso 2.2): `pipeline_runs` es el registro del *pipeline*
por lotes, y el estado de las llamadas a la IA lo vigila la comprobación `ai_provider` de `/health` (paso 2.3).

**`POST /pipeline/run`** (paso 4.3, decisión D3; `PipelineRunRequest` / `PipelineRunResponse`): la ejecución
programada que lanza GitHub Actions (`.github/workflows/daily-pipeline.yml` → `scripts/trigger_pipeline.sh`), a las
05:00 UTC y, si ese día no hay una previsión correcta, otra vez a las 08:00 (`scripts/forecast_ran_today.py`, paso 6.0).
Es la única que crea previsiones en el despliegue: el dashboard y el smoke test solo las leen.
Cuerpo opcional `{"train": "auto" | "always" | "never", "explain": bool, "weather": [WeatherHour] | null}`
(campos desconocidos → 422). **`weather`** (paso 6.0c): entre 24 y 168 filas `{time_utc, temperature_2m,
relative_humidity_2m, wind_speed_10m, shortwave_radiation, precipitation}` (horas en punto; sin zona = UTC; sin NaN).
Sustituye la llamada a Open-Meteo y la previsión queda con `weather_source="provided"`. Puede traer más horas de las
necesarias, porque la ejecución ingiere antes de predecir y el origen puede avanzar: se toman las 24 siguientes al
origen y, si falta alguna, 422 `validation_error` (con la ingesta ya hecha y la previsión registrada como `error`). Llama a
`PipelineService.run` y **espera a que termine** (segundos; decisión del usuario: síncrono, para que el job de Actions
salga en rojo si falla): 200 `{ingestion: IngestionReport, trained_model_version: str | null, forecast: Forecast}`
(`null` = no entrenó). Un paso que falla responde **su error de siempre** (tabla de abajo) y queda en `pipeline_runs`,
así que la ejecución se ve en `/pipeline/status` y en la vista de operación. **Token**: `PIPELINE_TOKEN` (`SecretStr`),
comparado en tiempo constante; sin token configurado (o en blanco) el endpoint está desactivado: 503
`pipeline_run_disabled` (decisión del usuario: seguro por defecto). Ni el token esperado ni el recibido se registran
nunca (las cabeceras no se registran y `Bearer …` está en la lista de redacción). **Una ejecución a la vez**: un *lock*
en `PipelineService`, que la API construye una vez por proceso → 409 `pipeline_running`. Cubre un proceso; con varios
*workers* o un CLI en paralelo no lo haría (en Render se arranca un solo proceso).

**`POST /explain`** (`ExplainRequest` / `ExplainResponse`): `{"origin": datetime | null}` (sin cuerpo = la última
previsión guardada) → `{origin, explanation, provider, ai_model}`. Explica una previsión **ya guardada** (nunca
números enviados por el cliente, para que el LLM no «explique» datos inventados) a partir del `ForecastSummary`
guardado con ella, y sustituye la explicación guardada. Así no llama a Open-Meteo ni carga el modelo: el texto
cita las mismas cifras (temperatura, MAE del modelo que la hizo) que se usaron al predecir, y sirve para previsiones
antiguas. A diferencia de `/forecast`, **no hay *fallback* al mock**: un fallo del proveedor es 502 `upstream_error`
(504 si es *timeout*) y la explicación anterior se conserva, para que el fallo se vea en la demo. 404 `forecast_not_found` si
no hay previsión para ese origen; 409 `summary_not_stored` si se guardó antes de que existieran los resúmenes (basta
un `POST /forecast` nuevo). Dos `/explain` simultáneos sobre la misma previsión: gana el último (aceptado; no hay
bloqueo).

**Límite de llamadas** ([`api/rate_limit.py`](energy_forecast/api/rate_limit.py), paso 6.4). `POST /forecast` y
`POST /explain` no piden token y cada llamada puede gastar una petición a Open-Meteo y otra a la IA de pago, así que
comparten un presupuesto de **6 llamadas por minuto y proceso** (ventana deslizante). Por encima: 429 `rate_limited`
con `Retry-After` en segundos, antes de validar el cuerpo o construir el servicio (una petición que luego da 422
también cuenta); las rechazadas con 429 no cuentan. No es por
cliente (detrás del proxy de Render todos parecen iguales): limita el gasto de la API, no reparte entre clientes. Las
lecturas y `POST /pipeline/run` (con token) no tienen límite.

En `/history`, `end` por defecto es la última hora con demanda conocida y `start`, una semana antes; las fechas sin
zona son UTC (igual que `origin`). Cada hora lleva la demanda real (o `null`) y la predicción **más reciente** para
ella (`null` si no hay): si varias ejecuciones predijeron la misma hora, gana la de origen más reciente (menor
antelación) y, a igual origen, la guardada la última. Salen todas las horas observadas (aunque su demanda sea `null`)
y las horas futuras que solo tienen predicción.

**Arranque**: `uvicorn energy_forecast.api.app:create_app --factory --no-access-log` (en Render, además
`--host 0.0.0.0 --port $PORT`). Con `--factory` importar
el módulo no tiene efectos (no lee `.env` ni configura logs) y una configuración inválida para el proceso al
arrancar. Los servicios se construyen con `bootstrap` desde los `Settings` de `create_app` la primera vez que una
ruta los necesita y se reutilizan ([`api/dependencies.py`](energy_forecast/api/dependencies.py)).
`JoblibModelStore` guarda en memoria el modelo cargado y solo vuelve a leer `model.joblib` cuando el fichero cambia
(inodo, fecha de modificación y tamaño; `save` lo reemplaza de forma atómica, así que siempre cambian), con un *lock*
para que varias peticiones simultáneas no lo carguen a la vez. Un reentrenamiento, incluso desde otro proceso, se usa
sin reiniciar la API, y deserializar el modelo (~170 ms) se paga una vez por modelo y no en cada `/forecast`, `/model`
o `/metrics` (medido en local: `/model` 2 ms y `/metrics` ~25 ms tras la primera llamada). Cada servicio tiene su
propio almacén, así que hay hasta tres copias en memoria (~2 MB cada una).

**Errores de la API** ([`api/errors.py`](energy_forecast/api/errors.py)). Todas las respuestas de error tienen el mismo
cuerpo, `{"error": {"code": str, "message": str, "request_id": str}}` (`ErrorResponse` en
[`api/schemas.py`](energy_forecast/api/schemas.py)). Los clientes deciden por `code`, no por el texto de `message`.

| Causa | HTTP | `code` | `message` |
|---|---|---|---|
| Petición inválida (validación de FastAPI/Pydantic, JSON mal formado) | 422 | `validation_error` | Campos y motivo (máx. 3) |
| `ValidationError` / `SchemaError` | 422 | `validation_error` | Mensaje de la excepción |
| `InsufficientHistoryError` | 422 | `insufficient_history` | Mensaje de la excepción |
| `OriginOutOfRangeError` (subclase de `ValidationError`): origen fuera de la ventana que sirve Open-Meteo | 422 | `origin_out_of_range` | Mensaje con la ventana válida |
| `ModelNotFoundError` | 503 | `model_unavailable` | Texto fijo |
| `ExternalServiceError` (Open-Meteo, NVIDIA) | 502 | `upstream_error` | Texto fijo |
| `ExternalTimeoutError` (subclase de la anterior): Open-Meteo o NVIDIA sin respuesta a tiempo | 504 | `upstream_timeout` | Texto fijo |
| `ForecastNotFoundError`: no hay previsión guardada (para ese origen o ninguna) | 404 | `forecast_not_found` | Mensaje de la excepción |
| `SummaryNotStoredError`: la previsión se guardó sin resumen | 409 | `summary_not_stored` | Mensaje de la excepción |
| `PipelineAlreadyRunningError`: ya hay una ejecución del pipeline en curso | 409 | `pipeline_running` | Mensaje de la excepción |
| `DataLoadError`: el dataset (ruta o URL) no se pudo leer (`/pipeline/run`) | 502 | `dataset_unavailable` | Texto fijo (el mensaje puede llevar rutas) |
| `AppError` de la propia API: token (401 `unauthorized`, 503 `pipeline_run_disabled`), límite de llamadas (429 `rate_limited`, con `Retry-After`) | el suyo | el suyo | el suyo |
| Ruta inexistente / método no permitido / otro `HTTPException` | 404 / 405 / el suyo | `not_found` / `method_not_allowed` / `http_<código>` | El de Starlette (texto fijo si es 5xx) |
| Cualquier otra excepción | 500 | `internal_error` | Texto fijo, sin traza |

**Fallos de dependencias externas** (paso 1.4). Open-Meteo sirve previsiones para horas de hoy − 93 días a
hoy + 15 días (comprobado el 2026-11-30); el cliente pide solo de hoy − 92 a hoy + 14 (un día de margen a cada lado,
porque la ventana de Open-Meteo se mueve cuando actualiza) y, fuera de ella, lanza `OriginOutOfRangeError` sin hacer la
petición. Si aun así Open-Meteo responde 400 «out of allowed range», se traduce al mismo error. Es un 422 porque lo
arregla quien llama (otro origen, o actualizar el dataset si el último dato es tan antiguo). El servicio comprueba el
histórico antes de pedir el tiempo, así que un origen sin histórico da `insufficient_history` y no se llama a la red.
Con los reintentos de urllib3 montados, un *read timeout* llega como `requests.ConnectionError` que envuelve
`MaxRetryError(ReadTimeoutError)`, no como `requests.Timeout`: el cliente mira la causa para dar 504. El cliente de
NVIDIA reconoce el `InferenceTimeoutError` de `huggingface_hub` (subclase de `TimeoutError`). El *timeout* de
Open-Meteo (10 s) es por intento: con 3 reintentos y *backoff*, una petición puede tardar ~45 s antes del 504.

**Tiempo de respaldo** (paso 6.0b). El plan gratuito de Open-Meteo limita peticiones por IP y día, y la IP de salida
de Render es compartida: otros pueden agotar la cuota (429). Si `next_hours` lanza `ExternalServiceError` (o su
subclase de *timeout*), `ForecastService` usa el tiempo **observado** en las mismas horas una semana antes
(`domain/weather_fallback.py`), registra un aviso y marca la previsión con `weather_source="fallback"`. La explicación
lo dice, el panel muestra un aviso naranja y el reintento de las 08:00 la trata como pendiente. Solo si a esas 24 horas
les falta algún dato se devuelve el error de Open-Meteo (502/504). `OriginOutOfRangeError` no se cubre: es un 422.

**Tiempo enviado por el operador** (paso 6.0c). Para sustituir una previsión de respaldo,
`python -m energy_forecast.cli.forecast_from_here <URL>` pide la previsión a Open-Meteo **desde la IP de quien lo
ejecuta** (con el mismo `OpenMeteoForecastClient`), desde la última hora con demanda que da `GET /history` (como mucho
5 días atrás) hasta 48 h después de ahora, y la envía en `POST /pipeline/run` con `PIPELINE_TOKEN` (leído del entorno de la *shell*, nunca de `.env`). La previsión
nueva es la más reciente, así que es la que se muestra; la de respaldo sigue guardada (nada se sobrescribe).

Las validaciones siempre son 422, nunca 400. En los 5xx el cliente recibe un texto fijo y la causa real (URL, detalle
del proveedor, traza) se escribe en el log con el `request_id`. Un `ValueError` del servicio no se traduce: es un 500,
porque también lo lanzan errores internos; la API valida antes su entrada para que llegue como 422.

**`request_id` y log de acceso** ([`api/middleware.py`](energy_forecast/api/middleware.py)). Cada petición tiene un
`request_id`: se reutiliza el `X-Request-ID` entrante si es seguro (1–64 caracteres `[A-Za-z0-9._-]`) y si no se genera
uno. Va en la cabecera `X-Request-ID` de todas las respuestas, en el cuerpo de error y en una línea de log por petición,
`event=request method=… path=… status=… latency_ms=… request_id=… client=…`, escrita en stdout (`status=-` si no llegó a
enviarse respuesta, p. ej. el cliente cortó). La ruta se registra re-codificada (`%0A`, espacios e `=` escapados) para
que no se puedan falsificar líneas ni campos. `client` es solo el primer token del `User-Agent` (p. ej.
`energy-forecast-dashboard/0.1.0`, `curl/8.7.1`, `Mozilla/5.0`) si tiene forma `producto/versión` con caracteres
`[A-Za-z0-9._-]`, y si no `-` (tampoco se escribe un secreto pegado en esa cabecera): así el log prueba que el
dashboard usa la API (decidido por el usuario, paso 3.4).
Nunca se registran cabeceras completas (`Authorization`), *query strings* ni
cuerpos. El access log propio de uvicorn sí incluye la *query string*, así que se desactiva al arrancar
(`--no-access-log`). Como red de seguridad, `setup_logging` (CLIs y API) usa un formateador que oculta valores con
forma de clave en cada línea y traza: `nvapi-…`, `Bearer …` y `api_key=` / `token=` / `secret=` / `password=`.

### 4.3 Borde IA: `ForecastSummary`

Lo calcula el dominio (`domain/summary.py`) y es lo único que recibe `AIClient.explain`: el LLM redacta, no calcula.

| Campo | Tipo |
|---|---|
| `period_start_local`, `period_end_local` | datetime (hora local) |
| `peak_time_local`, `peak_mw`, `valley_time_local`, `valley_mw`, `mean_mw` | datetime / float |
| `change_vs_last_week_pct` | float \| null (sin datos de la semana anterior) |
| `mean_temperature_c` | float |
| `is_holiday`, `is_weekend` | bool (alguna hora del periodo) |
| `model_mae_mw` | float \| null |
| `weather_source` | `open-meteo` \| `fallback` (por defecto `open-meteo`, para los resúmenes guardados antes de 6.0b) |

### 4.4 Resultados de entrenamiento

`TrainingResult` (`domain/models.py`) se serializa en `reports/metrics.json`: `model_version`, `best_model`,
`validation_metrics` y `metrics` (test) por modelo (`{mae, rmse, mape}`), `mae_by_hour`, periodos de
entrenamiento y test, y `features`. `IngestionReport` resume una ingesta (`rows_in`, `rows_valid`,
`rows_rejected`, `rows_written`).

### 4.5 Base de datos

Definida en `infrastructure/db.py` con SQLAlchemy Core; el motor sale de `DATABASE_URL`. En local, **SQLite**; en
el despliegue, **Postgres en Neon** (plan gratuito permanente; paso 5.4b), porque el disco del plan gratuito de Render
se borra en cada reinicio y cada vez que el servicio se duerme. El cambio solo tocó la infraestructura:
`create_db_engine` usa psycopg 3 para las URL `postgresql://` / `postgres://`, comprueba cada conexión antes de usarla
(`pool_pre_ping`: Neon se suspende tras 5 min sin uso) y usa *pools* pequeños. Los mismos tests de contrato de los
repositorios corren contra SQLite y contra un Postgres real (`TEST_DATABASE_URL`; job `postgres` del CI). El modelo
(`model.joblib`) sigue en disco: cada despliegue lo reentrena en el build.

| Tabla | Columnas | Escribe | Lee |
|---|---|---|---|
| `observations` | `time_utc` (PK), `load_mw` (nullable), variables meteo, indicadores | Ingesta | Entrenamiento, previsión, monitorización, `/history` |
| `predictions` | `run_id` + `target_time_utc` (PK), `created_at`, `origin`, `predicted_mw`, `model_version` | Previsión | Monitorización, `/history`, `/forecast/latest` |
| `forecasts` | `run_id` (PK, el de sus 24 `predictions`), `origin`, `created_at`, `model_version`, `explanation`, `provider`, `ai_model` | Previsión (predicciones y explicación en la misma transacción); `/explain` sustituye la explicación | `/forecast/latest` |
| `forecast_summaries` | `run_id` (PK), `summary` (JSON de `ForecastSummary`, horas locales con su desfase) | Previsión (siempre, también con `explain=false`) | `/explain` |
| `forecast_weather_sources` | `run_id` (PK), `weather_source` (`open-meteo` \| `fallback` \| `provided`) | Previsión (pasos 6.0b y 6.0c) | `/forecast/latest` |
| `pipeline_runs` | `run_id` (PK), `kind`, `status`, `started_at`, `finished_at`, `rows`, `error` | Ingesta, entrenamiento y previsión (CLIs y `POST /forecast`); `/explain` no | `/pipeline/status` |
| `rejected_observations` | `id` (PK), `run_id` (índice; el de la ingesta), `row_index` (posición de la fila en el origen, desde 0 y sin la cabecera), `rejection_reason`, `raw` (la fila original en JSON, con los valores tal como los leyó pandas) | Ingesta (solo añade) | `/pipeline/status` (recuento por ejecución) |

Cada previsión **añade** filas: nada se sobrescribe, porque la monitorización compara después cada predicción con
la demanda real. `forecasts`, `forecast_summaries`, `forecast_weather_sources` y `rejected_observations` llegaron en el
P. III: `init_schema` crea las tablas que falten (no añade columnas, por eso el resumen y el origen del tiempo van en
sus propias tablas), así que una BD anterior (también la de Neon) las recibe sin migración y sus ejecuciones antiguas
se leen igual (sin explicación, resumen ni `weather_source`).

### 4.6 Configuración (`.env`)

`DATASET_PATH`, `DATABASE_URL`, `MODEL_PATH`, `REPORTS_DIR`, `AI_PROVIDER` (`mock` por defecto | `nvidia`),
`AI_MOCK_MODE` (`ok` por defecto | `down` | `timeout`; solo con el mock: provoca los fallos del proveedor sin red),
`NVIDIA_API_KEY`, `NVIDIA_MODEL`, `LOG_LEVEL`, `PIPELINE_TOKEN` (secreto de `POST /pipeline/run`; vacío = desactivado).
Plantilla en `.env.example`, que también lista las variables que no lee `Settings`: `API_URL` (el dashboard, solo
del entorno del proceso, nunca de `.env`), `PORT` (la pone Render), las de los scripts y las de GitHub Actions; un
test comprueba que están todas las de `Settings` y `API_URL`. Todas son opcionales: sin ninguna, la API y el dashboard arrancan (IA mock).
Con `AI_PROVIDER=nvidia` y sin clave, la configuración es inválida (exit code `2`).

---

## 5. Estructura de paquetes

```text
energy_forecast/       # raíz del repositorio
  energy_forecast/
    domain/            # schema, models, errors, validator, features, modeling, evaluation, predictor, summary
    services/          # ingestion, training, forecast, queries (lecturas de la API), monitoring, pipeline (P. III)
    infrastructure/    # dataset_source, db, repositories, weather_client, ai_client, model_store
    cli/               # ingest, train, forecast, pipeline, bootstrap_data
    api/               # FastAPI: app, errors, middleware, dependencies, schemas, routers (P. III)
    bootstrap.py       # composición a partir de Settings
    config.py          # lectura de .env
    logging_config.py
  dashboard/           # P. III, Streamlit: solo consume la API. app.py (navegación) + app_pages/ (vistas),
                       # api_client.py (HTTP), shaping.py, ops.py y charts.py (lógica pura, con tests), state.py (caché)
  models/              # model.joblib (no versionado)
  reports/             # metrics.json, forecast_<origen>.json
  scripts/             # run_pipeline.sh (cron), trigger_pipeline.sh (Actions), smoke_test.py (comprobación del despliegue),
                       # forecast_ran_today.py (reintento de las 08:00 UTC)
  tests/               # domain/ services/ infrastructure/ cli/ + fakes.py, conftest.py, test_integration.py
  render.yaml          # despliegue en Render (Blueprint, paso 5.4)
  Dockerfile, docker-compose.yml, .dockerignore   # alternativa local al despliegue (paso 5.5): mismos comandos
```
