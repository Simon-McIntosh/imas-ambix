"""Committed records of the engine environments, and their verification.

An engine environment lives under the operator's home and is the one part of a
serve that git cannot recreate. Each engine a profile names therefore carries a
record under ``imas_ambix/agent/envs/<engine>/env-record.json`` holding the
interpreter it was built for, the resolved package set with a digest of each
installed distribution, and any source patches applied over it.

The record is taken from a live environment as it stands, so it describes the
environment that actually serves rather than the one its ``pyproject.toml``
asked for. A serve submission compares the environment it would use against
that record and refuses on the first difference, naming it. Left unchecked, a
drifted environment surfaces as an engine that fails to import after the
allocation has already been granted.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import subprocess
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

RECORD_FILENAME = "env-record.json"

# The record is a JSON document; its fields are validated where they are read.
EnvironmentRecord = dict[str, Any]

# A source patch applied over an environment outside the package installers is
# kept in a directory beside the environment, so the record can name it.
PATCHES_DIRECTORY = "source-patches"

# ``uv pip install`` names a distribution directory for the wheel it installed,
# and that spelling is the authoritative version of what is installed.
_INSTALLED_DIST = "*.dist-info"


def record_location(engine: str) -> Path:
    """Directory holding *engine*'s bundled project file and record."""
    return Path(str(resources.files("imas_ambix.agent.envs").joinpath(engine)))


def record_file(engine: str) -> Path:
    """Path of the committed record for *engine*."""
    return record_location(engine) / RECORD_FILENAME


def _normalize(name: str) -> str:
    """Normalize a distribution name the way the packaging spec does."""
    return re.sub(r"[-_.]+", "-", name).lower()


def site_packages(venv: Path) -> Path | None:
    """Return *venv*'s ``site-packages`` directory, or None when absent."""
    for candidate in sorted(venv.glob("lib/python*/site-packages")):
        if candidate.is_dir():
            return candidate
    return None


def interpreter(venv: Path) -> dict[str, str]:
    """Read the interpreter identity from *venv*'s ``pyvenv.cfg``.

    Reading the marker rather than running the interpreter keeps the check
    cheap and independent of a subprocess that a stalled filesystem could
    block. An absent or unreadable marker yields empty fields, which the
    comparison then reports as a difference.
    """
    try:
        text = (venv / "pyvenv.cfg").read_text(encoding="utf-8")
    except OSError:
        return {"implementation": "", "version": ""}
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip()
    return {
        "implementation": values.get("implementation", ""),
        "version": values.get("version_info") or values.get("version", ""),
    }


def _manifest_digest(info: Path) -> str:
    """Digest the file manifest of one installed distribution.

    ``RECORD`` lists every installed file with the hash the installer wrote, so
    a different version, a different wheel build of the same version, and a
    rebuilt distribution all produce a different manifest. The lines are sorted
    before hashing because an installer's traversal order is a property of the
    installer, not of the manifest.
    """
    try:
        text = (info / "RECORD").read_text(encoding="utf-8")
    except OSError:
        return ""
    lines = [
        f"{row[0]}\t{row[1] if len(row) > 1 else ''}"
        for row in csv.reader(io.StringIO(text))
        if row
    ]
    return "sha256:" + hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()


def distributions(venv: Path) -> dict[str, list[tuple[str, str]]]:
    """Map normalized distribution name to its installed (version, digest) list.

    A list rather than a single value so an environment carrying two versions
    of one distribution is visible as the difference it is, instead of one of
    them silently winning.
    """
    site = site_packages(venv)
    found: dict[str, list[tuple[str, str]]] = {}
    if site is None:
        return found
    for info in sorted(site.glob(_INSTALLED_DIST)):
        name, _, version = info.stem.rpartition("-")
        if not name:
            continue
        found.setdefault(_normalize(name), []).append((version, _manifest_digest(info)))
    return found


def source_patches(venv: Path) -> list[dict[str, str]]:
    """Describe every patch file applied over the environment, if any."""
    root = venv.parent / PATCHES_DIRECTORY
    if not root.is_dir():
        return []
    return [
        {
            "path": patch.relative_to(root).as_posix(),
            "digest": "sha256:" + hashlib.sha256(patch.read_bytes()).hexdigest(),
        }
        for patch in sorted(root.rglob("*"))
        if patch.is_file()
    ]


def snapshot(engine: str, venv: Path) -> EnvironmentRecord:
    """Take the record of *venv* as it stands."""
    return {
        "engine": engine,
        # Whether the record was read off a live environment or resolved from
        # the engine's declared dependencies, which is all that can be done for
        # an engine whose environment does not exist yet.
        "source": "measured",
        "interpreter": interpreter(venv),
        "packages": [
            {
                "name": normalized,
                "version": installed[0][0],
                "digest": installed[0][1],
                "digest_kind": "manifest",
            }
            for normalized, installed in sorted(distributions(venv).items())
            if installed
        ],
        "source_patches": source_patches(venv),
    }


def write_record(path: Path, record: EnvironmentRecord) -> None:
    """Write *record* to *path* as JSON a reader can diff."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    path.chmod(0o644)


def load_record(path: Path) -> EnvironmentRecord:
    """Read a committed record, refusing a document that is not one."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "packages" not in data:
        raise ValueError(f"{path} is not an environment record")
    return data


def requirements(record: EnvironmentRecord) -> list[str]:
    """Return the exact pins a rebuild installs, in record order."""
    return [
        f"{package['name']}=={package['version']}"
        for package in record.get("packages", [])
    ]


def differences(record: EnvironmentRecord, venv: Path) -> list[str]:
    """Return the ways *venv* differs from *record*, or an empty list.

    Each entry is one fact a reader can act on, and the list is ordered so the
    first is the most specific difference found.
    """
    found: list[str] = []
    wanted_interpreter = record.get("interpreter") or {}
    actual_interpreter = interpreter(venv)

    def _interpreter_text(identity: dict[str, str]) -> str:
        return (
            f"{identity.get('implementation') or 'unknown implementation'} "
            f"{identity.get('version') or '(unknown version)'}"
        )

    if wanted_interpreter.get("implementation") != actual_interpreter.get(
        "implementation"
    ) or wanted_interpreter.get("version") != actual_interpreter.get("version"):
        found.append(
            f"its interpreter is {_interpreter_text(actual_interpreter)} but the "
            f"record names {_interpreter_text(wanted_interpreter)}"
        )

    if site_packages(venv) is None:
        found.append(f"it has no site-packages directory under {venv}")
        return found

    installed = distributions(venv)
    recorded = {
        _normalize(str(package["name"])): package
        for package in record.get("packages", [])
    }
    for name in sorted(set(recorded) | set(installed)):
        wanted = recorded.get(name)
        have = installed.get(name, [])
        if wanted is None:
            found.append(
                f"{name} {'/'.join(version for version, _ in have)} is installed "
                f"but the record pins no such package"
            )
            continue
        if not have:
            found.append(f"{name} {wanted['version']} is recorded but not installed")
            continue
        versions = {version for version, _ in have}
        if len(have) > 1:
            found.append(
                f"{name} is installed at {', '.join(sorted(versions))} but the "
                f"record pins {wanted['version']}"
            )
            continue
        version, digest = have[0]
        if version != wanted["version"]:
            found.append(
                f"{name} {version} is installed but the record pins {wanted['version']}"
            )
        elif (
            wanted.get("digest_kind", "manifest") == "manifest"
            and digest != wanted["digest"]
        ):
            found.append(
                f"{name} {version} is installed from a build whose digest differs "
                f"from the record's"
            )

    wanted_patches = {
        str(patch["path"]): str(patch["digest"])
        for patch in record.get("source_patches", [])
    }
    actual_patches = {patch["path"]: patch["digest"] for patch in source_patches(venv)}
    for name in sorted(set(wanted_patches) | set(actual_patches)):
        if wanted_patches.get(name) != actual_patches.get(name):
            found.append(f"source patch {name!r} is not the one the record names")
    return found


def environment_problems(
    engine: str,
    venv: Path,
    *,
    record_path: Path | None = None,
) -> list[str]:
    """Return why *venv* does not match its committed record, or an empty list.

    The refusal names the missing record or the first difference, because that
    is the fact the operator acts on. It sits at submit for the same reason the
    weights preflight does: an environment drift found here costs a line of
    output rather than a granted allocation and a dead engine.
    """
    path = record_path or record_file(engine)
    try:
        record = load_record(path)
    except FileNotFoundError:
        return [
            f"No committed record for the {engine!r} engine environment: "
            f"no file at {path}.\n"
            f"  Take one from the environment as it stands with: "
            f"imas-ambix agent setup {engine} --record"
        ]
    except (OSError, ValueError) as exc:
        return [
            f"The committed record for {engine!r} at {path} is unreadable: {exc}.\n"
            f"  Re-take it with: imas-ambix agent setup {engine} --record"
        ]

    found = differences(record, venv)
    if not found:
        return []
    remainder = ""
    if len(found) > 1:
        remainder = f" (and {len(found) - 1} further difference"
        remainder += ")" if len(found) == 2 else "s)"
    return [
        f"Engine environment for {engine!r} differs from its committed record "
        f"at {path}: {found[0]}{remainder}.\n"
        f"  Re-take the record with: imas-ambix agent setup {engine} --record"
    ]


def _install_from_record(record: EnvironmentRecord, venv: Path) -> None:
    """Install every recorded pin into *venv* with ``uv pip``."""
    site = site_packages(venv)
    if site is None:
        raise RuntimeError(f"{venv} has no site-packages directory")
    identity = record.get("interpreter") or {}
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python-version",
            str(identity.get("version") or ""),
            "--target",
            str(site),
            *requirements(record),
        ],
        check=True,
    )


def build(
    record: EnvironmentRecord,
    venv: Path,
    *,
    install: Callable[[EnvironmentRecord, Path], None] | None = None,
) -> list[str]:
    """Rebuild *venv* from *record* and return the differences that remain.

    The record drives the rebuild: it names the interpreter the directory is
    laid out for and the exact package set installed into it. *install* is the
    installation step, defaulting to ``uv pip``, so a caller that already has
    the distributions at hand can supply its own without resolving them again.
    """
    identity = record.get("interpreter") or {}
    version = str(identity.get("version") or "")
    minor = ".".join(version.split(".")[:2]) or "3"
    site = venv / "lib" / f"python{minor}" / "site-packages"
    site.mkdir(parents=True, exist_ok=True)
    (venv / "pyvenv.cfg").write_text(
        f"implementation = {identity.get('implementation') or 'CPython'}\n"
        f"version_info = {version}\n",
        encoding="utf-8",
    )
    (install or _install_from_record)(record, venv)
    return differences(record, venv)
