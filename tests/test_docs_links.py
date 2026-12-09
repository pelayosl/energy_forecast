"""Every relative link of the documents a reader starts from points to a file of the repository, and every
`#anchor` to a heading of that file (steps 6.1-6.3)."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ["README.md", "RELEASE.md", "ARCHITECTURE.md"]
LINK = re.compile(r"\]\(((?!https?://|mailto:)[^)\s]+)\)")


def github_anchors(markdown: str) -> set[str]:
    """The anchors GitHub gives the headings: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"```.*?```", "", markdown, flags=re.DOTALL)
    headings = re.findall(r"^#{1,6}\s+(.+?)\s*$", text, flags=re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("document", DOCUMENTS)
def test_every_local_link_and_anchor_exists(document):
    links = LINK.findall((ROOT / document).read_text(encoding="utf-8"))
    broken = []
    for link in links:
        path, _, anchor = link.partition("#")
        target = ROOT / (path or document)
        if not target.exists():
            broken.append(link)
        elif anchor and target.suffix == ".md" and anchor not in github_anchors(target.read_text(encoding="utf-8")):
            broken.append(link)
    assert links and broken == []


def test_anchors_follow_github_rules():
    assert github_anchors("## Inicio rápido\n### Mayor error (solar, radiación)\n") == {
        "inicio-rápido",
        "mayor-error-solar-radiación",
    }

