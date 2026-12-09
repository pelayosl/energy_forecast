# One image for the API, the dashboard and the bootstrap (step 5.5): the local fallback for the Render deploy.
# Same Python as Render (.python-version) and the same requirements; the command comes from docker-compose.yml.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first: this layer is rebuilt only when requirements.txt changes
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY energy_forecast/ energy_forecast/
COPY dashboard/ dashboard/

# Non-root user. The state folders exist and belong to it, so the named volumes mounted there are writable
RUN useradd --create-home --uid 1000 app \
    && mkdir -p data models reports \
    && chown app:app data models reports
USER app

EXPOSE 8000 8501
