"""Rules for the Render Blueprint (`render.yaml`, step 5.4) that a typo would break silently until a deploy.

`yaml` is PyYAML, already installed with `huggingface_hub` (a runtime dependency): no new package.
"""

import pytest
import yaml

from energy_forecast.config import PROJECT_DIR, Settings

BLUEPRINT = PROJECT_DIR / "render.yaml"
SECRETS = {"NVIDIA_API_KEY", "PIPELINE_TOKEN", "DATABASE_URL"}
KNOWN_VARS = {name.upper() for name in Settings.model_fields} | {"API_URL"}


@pytest.fixture(scope="module")
def services() -> dict[str, dict]:
    spec = yaml.safe_load(BLUEPRINT.read_text(encoding="utf-8"))
    return {service["name"]: service for service in spec["services"]}


@pytest.fixture(scope="module")
def api(services) -> dict:
    return services["energy-forecast-api"]


@pytest.fixture(scope="module")
def dashboard(services) -> dict:
    return services["energy-forecast-dashboard"]


def env(service: dict) -> dict[str, dict]:
    return {var["key"]: var for var in service.get("envVars", [])}


def test_two_python_web_services(services):
    assert set(services) == {"energy-forecast-api", "energy-forecast-dashboard"}
    for service in services.values():
        assert service["type"] == "web"
        assert service["runtime"] == "python"
        assert service["healthCheckPath"].startswith("/")


def test_secrets_never_have_a_value_in_the_file(services):
    for service in services.values():
        for key in SECRETS & env(service).keys():
            var = env(service)[key]
            assert "value" not in var, f"{key} has a value in render.yaml"
            assert var.get("sync") is False or var.get("generateValue") is True


def test_every_variable_is_one_the_code_reads(services):
    for service in services.values():
        unknown = env(service).keys() - KNOWN_VARS
        assert not unknown, f"{service['name']}: unknown variables {sorted(unknown)} (typo?)"


def test_the_api_builds_its_data_and_model_and_starts_with_the_rehearsed_command(api):
    assert "pip install -r requirements.txt" in api["buildCommand"]
    assert "energy_forecast.cli.bootstrap_data" in api["buildCommand"]
    assert api["startCommand"] == ("python -m uvicorn energy_forecast.api.app:create_app --factory --no-access-log "
                                   "--host 0.0.0.0 --port $PORT")
    assert api["healthCheckPath"] == "/health"
    assert env(api)["DATASET_PATH"]["value"].startswith("https://")  # an empty disk downloads it (D2)


def test_the_dashboard_starts_with_the_rehearsed_command_and_asks_for_the_api_url(dashboard):
    assert dashboard["startCommand"] == ("python -m streamlit run dashboard/app.py "
                                         "--server.port $PORT --server.address 0.0.0.0")
    # A free service can't receive private-network traffic and a Blueprint can't reference a public URL,
    # so API_URL is the API's public URL, set once the API exists
    assert env(dashboard)["API_URL"].get("sync") is False


def test_the_api_keeps_its_data_in_an_external_database(api):
    # The free plan's disk is wiped on every restart and sleep (step 5.4b): DATABASE_URL must be set, as a secret
    assert env(api)["DATABASE_URL"].get("sync") is False
