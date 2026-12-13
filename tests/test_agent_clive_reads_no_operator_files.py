"""A router-mode launch reads nothing from the operator's home.

The launcher runs under every user's account, and the operator's home is mode
700, so any file it read there would work for the operator and fail for
everyone else. The router is the one authority a router-mode launch consults:
its card states each release's topology.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from imas_ambix.agent.clive import generate_clive_script
from tests.agent.catalog_fixture import serve_catalog

REPOSITORY = Path(__file__).resolve().parents[1]


def _card(release_id: str, *, annotated: bool) -> dict[str, object]:
    card: dict[str, object] = {"id": release_id, "max_model_len": 262_144}
    if annotated:
        card["ambix"] = {
            "accelerator_family": "H200",
            "accelerator_count": 4,
            "checkpoint_precision": "mxfp4+fp8",
        }
    return card


def _document(path: Path, release_id: str) -> Path:
    path.write_text(
        json.dumps(
            {
                "endpoints": [
                    {
                        "model_id": release_id,
                        "host": "127.0.0.1",
                        "port": 1,
                        "accelerator_family": "H200",
                        "accelerator_count": 4,
                        "checkpoint_precision": "mxfp4+fp8",
                        "max_context": 262_144,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    return path


def _list(launcher: Path, script: str) -> subprocess.CompletedProcess[str]:
    launcher.write_text(script, encoding="utf-8")
    launcher.chmod(0o755)
    return subprocess.run(
        [str(launcher), "--list"],
        capture_output=True,
        text=True,
        check=False,
        env=os.environ.copy(),
    )


def test_a_router_mode_launcher_embeds_no_document_path(tmp_path) -> None:
    document = _document(tmp_path / "endpoints.json", "release")
    with serve_catalog({"data": [_card("release", annotated=True)]}) as (site, _):
        site = site.model_copy(update={"endpoint_document_path": str(document)})
        script = generate_clive_script(site)

    assert "ENDPOINT_DOCUMENT=''\n" in script
    assert str(document) not in script
    assert str(Path.home()) not in script


def test_an_unreadable_document_does_not_stop_a_router_mode_launch(tmp_path) -> None:
    """The reported failure: another account cannot traverse the operator's home."""
    unreachable = tmp_path / "home" / "public" / "endpoints.json"
    with serve_catalog({"data": [_card("release", annotated=True)]}) as (site, _):
        site = site.model_copy(update={"endpoint_document_path": str(unreachable)})
        result = _list(tmp_path / "clive", generate_clive_script(site))

    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("release@4xh200\t")


def test_an_unannotated_card_is_refused_even_beside_a_readable_document(
    tmp_path,
) -> None:
    """The document is not consulted: the refusal names the router, not the file."""
    document = _document(tmp_path / "endpoints.json", "release")
    with serve_catalog({"data": [_card("release", annotated=False)]}) as (site, _):
        site = site.model_copy(update={"endpoint_document_path": str(document)})
        result = _list(tmp_path / "clive", generate_clive_script(site))

    assert result.returncode == 2
    assert "states no topology; the router must annotate its catalog" in result.stderr


def test_checked_in_claude_loaders_import_no_absolute_home_path() -> None:
    """A loader resolves ``~`` against the reader's home, never the author's.

    An absolute path into one user's home makes every other user's agent try to
    import that user's private guidance.
    """
    tracked = subprocess.run(
        ["git", "-C", str(REPOSITORY), "ls-files", "*CLAUDE.md"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    loaders = [REPOSITORY / name for name in tracked]
    assert loaders
    for loader in loaders:
        for line in loader.read_text(encoding="utf-8").splitlines():
            if line.startswith("@"):
                assert not line.startswith("@/home/"), f"{loader}: {line}"
