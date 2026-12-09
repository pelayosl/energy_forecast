# Release 1.0.0 — Previsión de demanda eléctrica en España a 24 h

Entrega final del Proyecto III de DSIA: qué contiene la versión y qué problemas conocidos tiene.

## Versión

| | |
|---|---|
| Versión | `1.0.0` (tag `v1.0.0`, se crea en el paso 6.6 del plan). Candidata anterior: `0.9.0rc1` (`v0.9.0-rc1`) |
| Dashboard | https://energy-forecast-dashboard-6n6k.onrender.com |
| API | https://energy-forecast-api-6n6k.onrender.com (`/docs`; `/health` devuelve la versión desplegada) |
| Código | https://github.com/pelayosl/energy_forecast (rama `main`; cada merge se despliega solo en Render) |
| Cómo se publica y se vuelve atrás | [README → Despliegue](README.md#despliegue) |

**Qué incluye.** Sobre el núcleo del Proyecto II (datos, modelo HGB, previsión de 24 h y explicación con un LLM), el
Proyecto III añade:

- **API FastAPI** con contratos Pydantic, el mismo cuerpo de error en todos los endpoints y `request_id` de punta a
  punta ([README → API](README.md#api)).
- **Dashboard Streamlit** con dos vistas: *Forecast* (previsión, explicación, histórico real frente a previsto) y
  *Operations* (salud, error real y deriva, ejecuciones, modelo, llamadas fallidas).
- **Automatización**: GitHub Actions lanza cada día a las 05:00 UTC `ingest → train si falta → forecast` en la API
  desplegada, con reintento a las 08:00; filas rechazadas en cuarentena; todo idempotente.
- **Calidad y monitorización**: validación contra el contrato del CSV, `pipeline_runs`, `/health`, MAE real frente al
  de test con aviso de deriva, smoke test.
- **Robustez ante servicios externos**: si Open-Meteo no responde, la previsión usa el tiempo observado una semana
  antes y lo marca; si el LLM falla, texto mock; el tiempo se puede enviar desde otra IP (`forecast_from_here`).
- **Despliegue** en Render + Postgres en Neon, ensayo de *rollback* y Docker Compose como alternativa local.
- **Arquitectura** documentada con el diagrama obligatorio ([`ARCHITECTURE.md`](ARCHITECTURE.md) §1) y **uso de IA**
  registrado paso a paso ([`AI_USAGE.md`](AI_USAGE.md)).

## Problemas conocidos

| Problema | Efecto | Estado |
|---|---|---|
| La previsión cubre las 24 h siguientes a la última hora con demanda publicada | A las 05:00 UTC es el **día en curso**: sirve para la operación del día, no para pujar en el mercado diario de mañana | Mejora posible: horizonte de ~48 h ([README](README.md#mejoras-posibles)) |
| **Día siguiente a un festivo o puente** | Los retardos de 24 h y 168 h traen demanda de festivo y el modelo se queda corto: el 9 de diciembre de 2026 (tras el puente del 7 y el festivo del 8) previó 30,5 GW a las 09:00 y hubo 36,6 GW; MAE real de 2.789 MW en esas 19 horas (4,4 veces el de test) | Visible en *Operations*; mejora posible: una *feature* "el día del retardo era festivo" |
| Error mayor a mediodía | Autoconsumo solar y radiación media de 5 ciudades: MAE de 929 MW a las 13:00 frente a 360 MW a las 4:00 | Analizado en [README → Limitaciones](README.md#mayor-error-a-mediodía-autoconsumo-solar-y-radiación-agregada) |
| Render gratuito duerme los servicios | La primera visita tras 15 min sin tráfico tarda ~1 min | Abrir el dashboard un par de minutos antes de usarlo |
| Cuota diaria de Open-Meteo por IP, compartida en Render | Algunos días la previsión se hace con el tiempo de la semana anterior (aviso naranja) | Reintento a las 08:00 y `forecast_from_here` |
| `POST /forecast` y `POST /explain` no piden token ni limitan peticiones | Cualquiera puede gastar llamadas a la IA de pago y cuota de Open-Meteo | Se revisa en el paso 6.4 |
| El *asset* `dataset-latest` se sustituye cada día | No queda registro de la versión exacta del CSV que leyó cada ingesta | Se revisa en el paso 6.4 |
| Respuestas de NVIDIA cortadas a 200 *tokens* | Algunas explicaciones salen del mock (`mock-fallback`); visto dos veces en el test real | Se revisa en el paso 6.4 |

## Comprobación hecha (2026-12-09)

- Docker desde cero con el código actual: todo sano en 35 s, `Smoke OK`, dashboard respondiendo.
- Despliegue: `/health` en `ok` con todos los checks, dashboard respondiendo (aún `0.9.0rc1`: la fase 6 se despliega
  al hacer merge).
- Fallo controlado en local (`AI_MOCK_MODE=down`): 502 `upstream_error` con su `request_id`, la misma línea en el log
  de la API y el proveedor IA *Degraded* en *Operations*.
