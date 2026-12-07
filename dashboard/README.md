# Dashboard (Streamlit)

Solo consume la API por HTTP (`api_client.py`); nunca accede a la BD ni al CSV (un test lo comprueba).

```bash
python -m uvicorn energy_forecast.api.app:create_app --factory          # API en :8000
python -m streamlit run dashboard/app.py                                # dashboard en :8501
```

`API_URL` apunta a la API (por defecto `http://localhost:8000`). `python -m` hace que el directorio raíz esté en
`sys.path`, de modo que las páginas importan `dashboard` y los contratos de la API.

| Fichero | Qué hace |
|---|---|
| `app.py` | Punto de entrada: configuración de página y navegación |
| `app_pages/product.py` | Vista de producto: previsión de 24 h, picos, comparación con la semana anterior, explicación IA, histórico |
| `app_pages/operations.py` | Vista de operación: `/health`, error en vivo y deriva, ejecuciones del pipeline, ficha del modelo, llamadas fallidas con su `request_id` |
| `api_client.py` | Cliente HTTP tipado; errores con su `request_id` |
| `shaping.py`, `ops.py`, `charts.py` | Lógica pura (tablas en hora de Madrid, estados, opciones de ECharts), con tests unitarios |
| `state.py` | Cliente compartido, lecturas en caché (60 s) y registro de errores para la vista de operación |
| `.streamlit/config.toml` | Colores de las series (azul = demanda real, naranja = predicción), validados con la skill `dataviz` |

La interfaz está en inglés y las horas siempre en hora de Madrid (decisiones del usuario, paso 3.2).

Fallo controlado para la demo: arranca la API con `AI_PROVIDER=mock AI_MOCK_MODE=down`, pulsa *Regenerate
explanation* (502 con su `request_id`) y abre *Operations*: `AI provider` en `Degraded` y la llamada en *Failed calls*.
