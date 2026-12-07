"""The project metadata must declare the nova-ingest distribution.

``imas_ambix.gs`` imports ``nova_ingest`` inside functions, so nothing at
module import time would fail if the distribution were undeclared — the
environment simply would not contain it.  The declaration is read from the
project metadata rather than from the installed environment, so the check
holds on a tree that has not been synced.
"""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = Path(os.environ.get("AMBX_PYPROJECT", ROOT / "pyproject.toml"))

NOVA_INGEST_SOURCE = {"path": "../nova/packages/nova-ingest", "editable": True}


def _project() -> dict:
    return tomllib.loads(PYPROJECT.read_text())


def _requirement_names(entries: list[str]) -> set[str]:
    return {
        re.split(r"[<>=!~\[;\s]", entry, maxsplit=1)[0].strip().lower()
        for entry in entries
    }


def test_nova_ingest_is_a_declared_dependency():
    project = _project()
    assert "nova-ingest" in _requirement_names(project["project"]["dependencies"])


def test_nova_ingest_is_sourced_from_the_nova_workspace_member():
    project = _project()
    sources = project["tool"]["uv"]["sources"]
    assert sources["nova-ingest"] == NOVA_INGEST_SOURCE
