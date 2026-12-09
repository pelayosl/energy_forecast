"""Release flow (step 5.6): the version `/health` reports is the one the README's deploy section documents."""

import re

from energy_forecast import __version__
from energy_forecast.config import PROJECT_DIR

# PEP 440 (`0.9.0`, `0.9.0rc1`); the git tag writes it as `v0.9.0` / `v0.9.0-rc1`
PEP440 = re.compile(r"^\d+\.\d+\.\d+(rc\d+)?$")


def git_tag(version: str) -> str:
    return "v" + re.sub(r"(rc\d+)$", r"-\1", version)


def version_row() -> str:
    """The *Versión* row of the table in the README's `## Despliegue` section."""
    readme = (PROJECT_DIR / "README.md").read_text(encoding="utf-8")
    assert "\n## Despliegue\n" in readme, "README.md has no '## Despliegue' section"
    section = readme.split("\n## Despliegue\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| Versión |")]
    assert len(rows) == 1, "the '## Despliegue' table needs exactly one '| Versión |' row"
    return rows[0]


def test_the_version_is_a_release_version():
    assert PEP440.match(__version__), __version__


def test_the_tag_name_follows_the_version():
    assert git_tag("0.9.0rc1") == "v0.9.0-rc1"
    assert git_tag("1.0.0") == "v1.0.0"


def test_the_readme_documents_the_version_in_the_code():
    row = version_row()
    assert f"`{__version__}`" in row
    assert f"`{git_tag(__version__)}`" in row
