"""Rules for the Docker packaging (step 5.5): the local fallback must run the same commands as Render and must
never bake a secret or the local data into the image. `yaml` is PyYAML, as in `test_render_blueprint.py`.
"""

import pytest
import yaml

from energy_forecast.config import PROJECT_DIR

COMPOSE = PROJECT_DIR / "docker-compose.yml"
DOCKERFILE = PROJECT_DIR / "Dockerfile"
DOCKERIGNORE = PROJECT_DIR / ".dockerignore"
BLUEPRINT = PROJECT_DIR / "render.yaml"

API_PORT = 8000
DASHBOARD_PORT = 8501


@pytest.fixture(scope="module")
def compose() -> dict[str, dict]:
    return yaml.safe_load(COMPOSE.read_text(encoding="utf-8"))["services"]


@pytest.fixture(scope="module")
def render_commands() -> dict[str, str]:
    spec = yaml.safe_load(BLUEPRINT.read_text(encoding="utf-8"))
    return {service["name"]: service["startCommand"] for service in spec["services"]}


def ignored_patterns() -> set[str]:
    lines = DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def test_three_services_from_one_image(compose):
    assert set(compose) == {"bootstrap", "api", "dashboard"}
    images = {service.get("image") for service in compose.values()}
    assert len(images) == 1 and None not in images
    assert [name for name, service in compose.items() if "build" in service] == ["bootstrap"]  # built once


def test_the_api_and_the_dashboard_start_exactly_as_on_render(compose, render_commands):
    assert compose["api"]["command"] == render_commands["energy-forecast-api"].replace("$PORT", str(API_PORT))
    assert compose["dashboard"]["command"] == (
        render_commands["energy-forecast-dashboard"].replace("$PORT", str(DASHBOARD_PORT)))


def test_the_bootstrap_runs_once_before_the_api_and_the_dashboard_waits_for_a_healthy_api(compose):
    # Retrains like every Render build (no model trained by older code) and stores a forecast, which the dashboard
    # only shows (6.0); a model from an earlier `up` keeps the fallback usable offline
    assert compose["bootstrap"]["command"] == (
        'sh -c "(python -m energy_forecast.cli.bootstrap_data --retrain && python -m energy_forecast.cli.forecast)'
        ' || test -f models/model.joblib"')
    assert compose["bootstrap"]["restart"] == "no"
    assert compose["api"]["depends_on"]["bootstrap"]["condition"] == "service_completed_successfully"
    assert compose["dashboard"]["depends_on"]["api"]["condition"] == "service_healthy"
    assert "healthcheck" in compose["api"] and "healthcheck" in compose["dashboard"]


def test_the_dashboard_talks_to_the_api_over_the_compose_network(compose):
    assert compose["dashboard"]["environment"]["API_URL"] == f"http://api:{API_PORT}"


def test_dot_env_is_optional_and_can_never_point_the_containers_at_production(compose):
    # `.env` may hold the Neon URL or a local CSV path: the containers always use their own SQLite and the release CSV
    for name in ("bootstrap", "api"):
        service = compose[name]
        assert service["env_file"] == [{"path": ".env", "required": False}]
        assert service["environment"]["DATABASE_URL"] == "sqlite:///data/energy.db"
        assert service["environment"]["DATASET_PATH"].startswith("https://")
        assert service["environment"]["MODEL_PATH"] == "models/model.joblib"  # on the volumes, whatever `.env` says
        assert service["environment"]["REPORTS_DIR"] == "reports"


def test_the_data_and_the_model_live_in_volumes_shared_by_the_bootstrap_and_the_api(compose):
    assert set(compose["bootstrap"]["volumes"]) == set(compose["api"]["volumes"])
    targets = {volume.split(":")[1] for volume in compose["api"]["volumes"]}
    assert targets == {"/app/data", "/app/models", "/app/reports"}


def test_secrets_and_local_state_never_enter_the_image():
    ignored = ignored_patterns()
    assert {".env", ".git", ".venv", "data", "models", "reports"} <= ignored


def test_the_image_matches_the_deployed_python_and_does_not_run_as_root():
    dockerfile = DOCKERFILE.read_text(encoding="utf-8")
    python = (PROJECT_DIR / ".python-version").read_text(encoding="utf-8").strip()
    assert f"FROM python:{python}-slim" in dockerfile
    assert "\nUSER " in dockerfile
