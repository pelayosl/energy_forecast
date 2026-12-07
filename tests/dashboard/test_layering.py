"""The dashboard only talks HTTP to the API (ARCHITECTURE §2): it never reaches the database, the CSV or the
services, even through a transitive import."""

import ast
import subprocess
import sys
from pathlib import Path

DASHBOARD = Path(__file__).resolve().parents[2] / "dashboard"
# Pure Pydantic contracts and the package version: the only parts of `energy_forecast` the dashboard may import
# `domain.monitoring` is pure too: the dashboard reads the drift rule constants from it
ALLOWED = {"energy_forecast.__version__", "energy_forecast.domain.models", "energy_forecast.api.schemas",
           "energy_forecast.domain.monitoring"}
FORBIDDEN_AT_RUNTIME = ("energy_forecast.infrastructure", "energy_forecast.services", "energy_forecast.bootstrap",
                        "sqlalchemy", "sqlite3")


def _imported_modules(path: Path) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            # `from energy_forecast import services` names the submodule only in the alias
            if node.module == "energy_forecast":
                modules.update(f"{node.module}.{alias.name}" for alias in node.names)
            else:
                modules.add(node.module)
    return modules


def test_from_package_imports_are_checked_by_name(tmp_path):
    path = tmp_path / "app.py"
    path.write_text("from energy_forecast import services, __version__\n", encoding="utf-8")

    assert _imported_modules(path) == {"energy_forecast.services", "energy_forecast.__version__"}


def test_dashboard_imports_only_the_api_contracts():
    files = sorted(DASHBOARD.rglob("*.py"))
    assert files

    for path in files:
        from_package = {m for m in _imported_modules(path) if m.split(".")[0] == "energy_forecast"}
        assert from_package <= ALLOWED, f"{path.name} imports {from_package - ALLOWED}"


def test_importing_the_dashboard_loads_no_database_or_service_code():
    """In a fresh interpreter: a transitive import (e.g. through `energy_forecast.api.__init__`) would show here."""
    modules = "dashboard.api_client, dashboard.shaping, dashboard.charts, dashboard.state"  # pages are scripts
    code = f"import sys, {modules}; print(*sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            cwd=DASHBOARD.parent).stdout.split()

    assert not [m for m in loaded if m.startswith(FORBIDDEN_AT_RUNTIME)]
