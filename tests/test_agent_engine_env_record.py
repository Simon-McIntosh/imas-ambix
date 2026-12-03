"""Engine environment records: taking one, rebuilding from it, refusing drift."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

from imas_ambix.agent import envs
from imas_ambix.agent.envs import record as record_mod
from imas_ambix.agent.profile import SiteConfig, list_profiles, load_profile
from imas_ambix.agent.slurm import engine_environment_problems

# A stand-in distribution index: name -> version -> installed files. The
# installer below writes those files and a RECORD for them the way a wheel
# installer does, so a record taken from a built environment describes real
# bytes rather than the record that produced them.
_CATALOGUE: dict[str, dict[str, dict[str, bytes]]] = {
    "six": {
        "1.16.0": {"six.py": b"# six 1.16.0\n"},
        "1.17.0": {"six.py": b"# six 1.17.0\n"},
    },
    "click": {
        "8.1.7": {"click/__init__.py": b"# click 8.1.7\n"},
    },
}


def _hash(data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
    return "sha256=" + digest.rstrip(b"=").decode()


def _install_packages(site: Path, packages: list[tuple[str, str]]) -> None:
    """Install *packages* into *site* the way a wheel installer lays them out."""
    for name, version in packages:
        files = _CATALOGUE[name][version]
        info = site / f"{name}-{version}.dist-info"
        info.mkdir(parents=True, exist_ok=True)
        for relative, content in files.items():
            target = site / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
        (info / "METADATA").write_text(
            f"Name: {name}\nVersion: {version}\n", encoding="utf-8"
        )
        rows = [
            f"{relative},{_hash(content)},{len(content)}"
            for relative, content in files.items()
        ]
        rows.append(f"{name}-{version}.dist-info/METADATA,,")
        (info / "RECORD").write_text("\n".join(rows) + "\n", encoding="utf-8")


def _make_environment(venv: Path, packages: list[tuple[str, str]]) -> Path:
    """Create a venv-shaped directory holding *packages*."""
    site = venv / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    (venv / "pyvenv.cfg").write_text(
        "implementation = CPython\nversion_info = 3.12.11\n",
        encoding="utf-8",
    )
    _install_packages(site, packages)
    return venv


def _installer(packages: list[tuple[str, str]]):
    """Return an install step that lays down *packages* whatever the record says."""

    def install(record: dict, venv: Path) -> None:
        site = record_mod.site_packages(venv)
        assert site is not None
        _install_packages(site, packages)

    return install


def _seed_record(tmp_path: Path) -> tuple[Path, dict]:
    """Take a record of a small environment and write it as a record file.

    The environment is built first and the record is then taken from it, which
    is the order the deliverable requires: the record of an existing
    environment is taken from the environment as it stands.
    """
    seed = _make_environment(
        tmp_path / "seed",
        [("six", "1.16.0"), ("click", "8.1.7")],
    )
    record = record_mod.snapshot("vllm", seed)
    path = tmp_path / "env-record.json"
    record_mod.write_record(path, record)
    return path, record


def test_environment_built_from_a_record_is_accepted(tmp_path: Path) -> None:
    """A small environment rebuilt from the record matches that record."""
    path, record = _seed_record(tmp_path)
    venv = tmp_path / "rebuilt"

    remaining = record_mod.build(
        record,
        venv,
        install=_installer([("six", "1.16.0"), ("click", "8.1.7")]),
    )

    assert remaining == []
    assert record_mod.environment_problems("vllm", venv, record_path=path) == []


def test_altered_package_is_refused_naming_it(tmp_path: Path) -> None:
    """One installed package at another version is refused, naming it."""
    path, record = _seed_record(tmp_path)
    venv = tmp_path / "altered"

    record_mod.build(
        record,
        venv,
        install=_installer([("six", "1.17.0"), ("click", "8.1.7")]),
    )
    problems = record_mod.environment_problems("vllm", venv, record_path=path)

    assert problems
    assert "six" in problems[0]
    assert "1.17.0" in problems[0]
    assert "1.16.0" in problems[0]
    # The package that did not change is not named as the difference.
    assert "click" not in problems[0]


def test_environment_without_a_record_is_refused_naming_it(tmp_path: Path) -> None:
    """An environment with no record is refused, naming the missing record."""
    venv = _make_environment(tmp_path / "venv", [("six", "1.16.0")])
    missing = tmp_path / "absent" / "env-record.json"

    problems = record_mod.environment_problems("vllm", venv, record_path=missing)

    assert problems
    assert str(missing) in problems[0]


def test_source_patch_is_recorded_and_verified(tmp_path: Path) -> None:
    """A patch applied over the environment is part of the record."""
    env_root = tmp_path / "envs"
    venv = _make_environment(env_root / "vllm" / ".venv", [("six", "1.16.0")])
    patches = env_root / "vllm" / record_mod.PATCHES_DIRECTORY
    patches.mkdir(parents=True)
    (patches / "serving.patch").write_text("--- a\n+++ b\n", encoding="utf-8")

    record = record_mod.snapshot("vllm", venv)
    assert [patch["path"] for patch in record["source_patches"]] == ["serving.patch"]
    assert record_mod.differences(record, venv) == []

    (patches / "serving.patch").write_text("--- a\n+++ changed\n", encoding="utf-8")
    assert record_mod.differences(record, venv) == [
        "source patch 'serving.patch' is not the one the record names"
    ]


def test_submit_path_refuses_a_drifted_environment(tmp_path: Path, monkeypatch) -> None:
    """The serve pre-submit check refuses an environment that drifted."""
    path, _record = _seed_record(tmp_path)
    env_root = tmp_path / "envs"
    site = SiteConfig(engine_env_root=str(env_root), partition="betelgeuse")
    venv = site.venv_path("vllm")
    _make_environment(venv, [("six", "1.17.0"), ("click", "8.1.7")])
    interpreter = site.python_path("vllm")
    interpreter.parent.mkdir(parents=True, exist_ok=True)
    interpreter.write_text("#!/bin/sh\n", encoding="utf-8")
    interpreter.chmod(0o755)

    monkeypatch.setattr(record_mod, "record_file", lambda engine: path)

    problems = engine_environment_problems(load_profile("deepseek-v4-flash"), site)

    assert len(problems) == 1
    assert "six" in problems[0]
    assert "1.17.0" in problems[0]


def test_committed_records_cover_every_profiled_engine() -> None:
    """Every engine a committed profile names has a committed record."""
    engines = {load_profile(slug).engine.type for slug in list_profiles()}

    assert engines == {"vllm", "sglang", "ktransformers"}
    for engine in sorted(engines):
        path = record_mod.record_file(engine)
        assert path.is_file(), f"no committed record for {engine!r} at {path}"
        record = record_mod.load_record(path)
        assert record["engine"] == engine
        assert record["interpreter"]["version"], f"{engine!r} names no interpreter"
        assert record["packages"], f"{engine!r} pins no packages"


def test_bundled_records_sit_beside_the_engine_project_files() -> None:
    """A record resolves through the bundled directory its project file is in."""
    package_dir = Path(str(envs.__file__)).parent
    for engine in ("vllm", "sglang", "ktransformers"):
        assert record_mod.record_file(engine).parent == package_dir / engine
