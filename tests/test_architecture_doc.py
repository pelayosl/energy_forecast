"""ARCHITECTURE.md keeps the mandatory system diagram (step 6.1, course PDF "REQUISITOS OBLIGATORIOS")."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = (ROOT / "ARCHITECTURE.md").read_text(encoding="utf-8")


def diagram() -> str:
    blocks = re.findall(r"```mermaid\r?\n(.*?)```", DOC, re.S)
    assert len(blocks) == 1, "one system diagram, the one exported to docs/"
    return blocks[0]


def test_the_diagram_has_every_stage_the_course_asks_for():
    text = diagram()
    for stage in ("Fuentes de datos", "Ingesta", "Raw / Bronze", "Validación y calidad", "Cuarentena",
                  "Reprocesamiento", "Silver", "Gold", "Motor de decisión", "Serving", "Usuario de negocio",
                  "Orquestador", "Monitorización"):
        assert stage in text, stage


def test_control_and_monitoring_are_dashed_flows():
    # Every edge line touching a control node, in either direction or with a label: solid ones use `--` or `==`
    control = re.compile(r"\b(ORQ|MON|PIP)\b")
    edges = [line for line in diagram().splitlines() if control.search(line) and re.search(r"->|--|==", line)]
    assert len(edges) >= 6
    solid = [line.strip() for line in edges if re.search(r"--|==", line)]
    assert solid == []


def test_the_exported_source_is_the_diagram_of_the_doc():
    # `docs/arquitectura_sistema.svg` / `.png` are rendered from this file (command in ARCHITECTURE §1.1)
    source = (ROOT / "docs" / "arquitectura_sistema.mmd").read_text(encoding="utf-8")
    assert source.replace("\r\n", "\n").strip() == diagram().replace("\r\n", "\n").strip()


def test_every_local_link_of_the_doc_exists():
    links = re.findall(r"\]\(((?!https?://|#)[^)#]+)", DOC)
    assert "docs/arquitectura_sistema.svg" in links
    missing = [link for link in links if not (ROOT / link).exists()]
    assert missing == []
