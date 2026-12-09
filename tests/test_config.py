"""Tests for `config` (pydantic-settings)."""

import pytest
from pydantic import ValidationError

from energy_forecast.config import DEFAULT_NVIDIA_MODEL, PROJECT_DIR, Settings, load_settings

ENV_VARS = [name.upper() for name in Settings.model_fields]  # every setting, so a new one is cleaned too
ENV_EXAMPLE = PROJECT_DIR / ".env.example"
# Read from the process environment by something other than `Settings` (they must still be documented)
NON_SETTINGS_VARS = {"API_URL"}


def env_example_keys() -> set[str]:
    """Variable names in `.env.example`, active (`KEY=value`) or commented out (`# KEY=value`)."""
    keys = set()
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        text = line.strip().removeprefix("#").strip()
        name, sep, _ = text.partition("=")
        if sep and name.isidentifier() and name.isupper():
            keys.add(name)
    return keys


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Removes the project's variables from the environment so the machine's setup doesn't leak into the tests."""
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_defaults_use_mock_provider():
    # Arrange / Act
    settings = Settings(_env_file=None)

    # Assert
    assert settings.ai_provider == "mock"
    assert settings.nvidia_api_key is None
    assert settings.nvidia_model == DEFAULT_NVIDIA_MODEL
    assert settings.log_level == "INFO"


def test_reads_values_from_environment(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "nvidia")
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-key")
    monkeypatch.setenv("NVIDIA_MODEL", "owner/model")
    monkeypatch.setenv("LOG_LEVEL", "DEBUG")

    settings = Settings(_env_file=None)

    assert settings.ai_provider == "nvidia"
    assert settings.nvidia_api_key.get_secret_value() == "nvapi-test-key"
    assert settings.nvidia_model == "owner/model"
    assert settings.log_level == "DEBUG"


def test_api_key_is_hidden_in_repr_and_errors():
    settings = Settings(_env_file=None, ai_provider="nvidia", nvidia_api_key="nvapi-secret-value")

    assert "nvapi-secret-value" not in repr(settings)
    assert "nvapi-secret-value" not in str(settings.model_dump())


def test_pipeline_token_is_optional_and_hidden(monkeypatch):
    assert Settings(_env_file=None).pipeline_token is None  # unset: `POST /pipeline/run` is disabled

    monkeypatch.setenv("PIPELINE_TOKEN", "test.pipeline.value")
    settings = Settings(_env_file=None)

    assert settings.pipeline_token.get_secret_value() == "test.pipeline.value"
    assert "test.pipeline.value" not in repr(settings)


@pytest.mark.parametrize("value", ["", "   "])
def test_a_blank_pipeline_token_counts_as_unset(monkeypatch, value):
    """`PIPELINE_TOKEN=` (as in `.env.example`) must not become a token that an empty `Bearer` would match."""
    monkeypatch.setenv("PIPELINE_TOKEN", value)

    assert Settings(_env_file=None).pipeline_token is None


def test_the_pipeline_token_is_stripped(monkeypatch):
    """A value pasted with a trailing newline must still match: HTTP strips the header value's outer spaces."""
    monkeypatch.setenv("PIPELINE_TOKEN", "  test.pipeline.value\n")

    assert Settings(_env_file=None).pipeline_token.get_secret_value() == "test.pipeline.value"


def test_unknown_ai_provider_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ai_provider="openai")


def test_hf_provider_is_no_longer_accepted():
    # D13: the real provider is NVIDIA; Hugging Face Inference Providers is not used
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ai_provider="hf")


@pytest.mark.parametrize(
    ("api_key", "model", "message"),
    [(None, "owner/model", "NVIDIA_API_KEY"), ("  ", "owner/model", "NVIDIA_API_KEY"), ("nvapi-x", " ", "NVIDIA_MODEL")],
    ids=["no-key", "blank-key", "blank-model"],
)
def test_nvidia_provider_requires_key_and_model(api_key, model, message):
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None, ai_provider="nvidia", nvidia_api_key=api_key, nvidia_model=model)


def test_relative_paths_are_resolved_against_project_dir():
    settings = Settings(_env_file=None)

    assert settings.model_path == PROJECT_DIR / "models" / "model.joblib"
    assert settings.reports_dir == PROJECT_DIR / "reports"
    assert settings.model_path.is_absolute()


def test_absolute_paths_are_kept(tmp_path):
    settings = Settings(_env_file=None, model_path=tmp_path / "model.joblib", reports_dir=tmp_path)

    assert settings.model_path == tmp_path / "model.joblib"
    assert settings.reports_dir == tmp_path


@pytest.mark.parametrize(
    "url",
    [
        "https://example.org/energy_weather_es_hourly.csv",
        "http://example.org/energy_weather_es_hourly.csv",
        "file:///tmp/energy_weather_es_hourly.csv",  # also accepted by `CsvDatasetSource`
    ],
)
def test_dataset_url_is_not_treated_as_a_path(url):
    settings = Settings(_env_file=None, dataset_path=url)

    assert settings.dataset_path == url


def test_relative_sqlite_url_points_inside_project_dir():
    settings = Settings(_env_file=None, database_url="sqlite:///data/energy.db")

    assert settings.database_url.startswith("sqlite:///")
    assert settings.database_url.endswith("energy.db")
    assert PROJECT_DIR.as_posix() in settings.database_url.replace("\\", "/")


def test_non_sqlite_database_url_is_kept():
    url = "postgresql://user:password@localhost:5432/energy"

    settings = Settings(_env_file=None, database_url=url)

    assert settings.database_url == url


def test_settings_are_immutable():
    settings = Settings(_env_file=None)

    with pytest.raises(ValidationError):
        settings.ai_provider = "nvidia"


def test_load_settings_returns_settings(monkeypatch):
    monkeypatch.setenv("AI_PROVIDER", "mock")

    assert isinstance(load_settings(), Settings)


def test_mock_settings_fixture_points_to_tmp_path(mock_settings, tmp_path):
    assert mock_settings.ai_provider == "mock"
    assert mock_settings.model_path.is_relative_to(tmp_path)
    assert mock_settings.reports_dir.is_relative_to(tmp_path)
    assert tmp_path.as_posix() in mock_settings.database_url.replace("\\", "/")


def test_env_example_lists_every_variable():
    # Arrange
    expected = set(ENV_VARS) | NON_SETTINGS_VARS

    # Act
    missing = expected - env_example_keys()

    # Assert
    assert not missing, f".env.example does not document: {sorted(missing)}"


def test_env_example_is_a_valid_mock_configuration():
    # Arrange / Act: what a fresh clone gets after `cp .env.example .env`
    settings = Settings(_env_file=ENV_EXAMPLE)

    # Assert: safe defaults, no secrets needed
    assert settings.ai_provider == "mock"
    assert settings.ai_mock_mode == "ok"
    assert settings.pipeline_token is None


def test_an_invalid_configuration_never_shows_the_secrets_it_received():
    # Arrange: found in the first Render build, where the error printed the tail of the input dict, i.e. the
    # generated PIPELINE_TOKEN. The model-level check (nvidia without a key) sees every field, secrets included
    token = "pipeline-token-that-must-not-leak-0123456789"

    # Act
    with pytest.raises(ValidationError) as error:
        Settings(_env_file=None, ai_provider="nvidia", pipeline_token=token)

    # Assert
    assert "NVIDIA_API_KEY is required" in str(error.value)
    assert token not in str(error.value)
    assert token[-12:] not in str(error.value)


@pytest.mark.parametrize("url", ["sqlite:///:memory:", "sqlite://"])
def test_in_memory_sqlite_url_is_kept(url):
    """Not turned into a file named `:memory:` inside the project."""
    assert Settings(_env_file=None, database_url=url).database_url == url


def test_log_level_is_case_insensitive():
    assert Settings(_env_file=None, log_level="info").log_level == "INFO"


def test_unknown_log_level_is_a_config_error():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="loud")


@pytest.mark.parametrize(("alias", "level"), [("warn", "WARNING"), ("FATAL", "CRITICAL")])
def test_log_level_aliases_of_the_logging_module_are_accepted(alias, level):
    """`logging` accepts WARN and FATAL: a deployment that used them must keep starting."""
    assert Settings(_env_file=None, log_level=alias).log_level == level


def test_in_memory_sqlite_url_with_options_is_kept():
    url = "sqlite:///:memory:?cache=shared"
    assert Settings(_env_file=None, database_url=url).database_url == url
