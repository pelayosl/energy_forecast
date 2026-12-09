"""`create_db_engine` with Postgres URLs (step 5.4b, Neon). No connection is opened: engines connect lazily."""

import pytest

from energy_forecast.config import Settings
from energy_forecast.infrastructure.db import create_db_engine

NEON_STYLE_URL = "postgresql://user:s3cret-pass@ep-example-123.eu-central-1.aws.neon.tech/neondb?sslmode=require"


@pytest.mark.parametrize("url", [NEON_STYLE_URL, NEON_STYLE_URL.replace("postgresql://", "postgres://", 1)])
def test_a_plain_postgres_url_uses_the_installed_psycopg_driver(url):
    # Arrange / Act: Neon and most providers give `postgresql://` (or `postgres://`); SQLAlchemy would pick psycopg2
    engine = create_db_engine(url)

    # Assert
    assert engine.dialect.name == "postgresql"
    assert engine.dialect.driver == "psycopg"
    assert engine.url.query["sslmode"] == "require"  # the rest of the URL is kept


@pytest.mark.parametrize("scheme", ["postgresql+psycopg://", "postgres+psycopg://"])
def test_an_explicit_driver_is_kept(scheme):
    engine = create_db_engine(NEON_STYLE_URL.replace("postgresql://", scheme, 1))

    assert engine.dialect.name == "postgresql"
    assert engine.dialect.driver == "psycopg"


def test_postgres_connections_are_checked_before_use_and_the_pool_is_bounded():
    # A free Postgres (Neon) suspends after 5 min idle and drops the pool's connections: test them on checkout.
    # `_pre_ping` and `_timeout` are private (SQLAlchemy has no public getter); `size()` is public
    engine = create_db_engine(NEON_STYLE_URL)

    assert engine.pool._pre_ping is True
    assert engine.pool.size() == 5
    assert engine.pool._timeout == 10


def test_the_password_never_shows_in_the_engine_or_the_settings():
    engine = create_db_engine(NEON_STYLE_URL)
    settings = Settings(_env_file=None, database_url=NEON_STYLE_URL)

    assert "s3cret-pass" not in repr(engine)
    assert "s3cret-pass" not in repr(settings)
    assert settings.database_url == NEON_STYLE_URL  # still readable where it is needed
