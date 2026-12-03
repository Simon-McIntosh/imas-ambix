"""Shared registration records for running model serves.

A registration is a route candidate, not availability evidence. Callers must
still reconcile job liveness and successfully probe the registered endpoint
before using it as an upstream.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import logging
import os
import re
import sys
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from imas_ambix.agent.vllm_catalog import validate_catalog_metadata

_LOGGER = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from imas_ambix.agent.profile import SiteServerConfig

_SAFE_JOB_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
_ROUTER_COMMENT_PREFIX = "ambix-router;"


def _short_host(host: str) -> str:
    """Return a host's short name: the node name without its cluster component.

    The component is dropped only when what follows it still reads as a node
    name, which needs the second separator: ``98dci4-gpu-0003`` is
    ``gpu-0003``, while ``gpu-0003`` and ``node-a`` are already short names and
    come back unchanged.
    """
    parts = host.split("-")
    return "-".join(parts[1:]) if len(parts) >= 3 else host


def _engine_id(host: str, port: int) -> str:
    """Return an engine's identity: its host short name and its port."""
    return f"{_short_host(host)}:{port}"


def host_name(host: str) -> str:
    """Return the node name a host spelling denotes, without domain or cluster part.

    A registration records the name the node itself reports, which is the fully
    qualified ``98dci4-gpu-0003.iter.org``, while a site declares the
    scheduler's ``98dci4-gpu-0003``. Both name one machine, so placement
    compares them through this form rather than through their raw spelling. An
    engine id keeps the spelling its registration carried, because that id
    identifies a port on one allocation and is not a statement about a node.
    """
    return _short_host(host.split(".", 1)[0])


def _server_index(servers: Sequence[SiteServerConfig]) -> dict[str, str]:
    """Map every spelling of a declared server onto its declared name.

    A registration may name its server by declaration name or carry only the
    host it ran on, and the host may be spelled with or without its cluster
    and domain components, so every form each of those takes is accepted. The
    first spelling of a name wins, so a declaration order decides between two
    servers that share one.
    """
    index: dict[str, str] = {}
    for server in servers:
        for key in (
            server.name,
            server.host,
            _short_host(server.host),
            host_name(server.host),
        ):
            if key:
                index.setdefault(key, server.name)
    return index


def _server_key(registration: ServeRegistration, index: dict[str, str]) -> str:
    """Return the servers-array entry this engine belongs under.

    A registration that names a declared server is grouped under it. Anything
    else -- a record written before servers had names, or a name this site does
    not declare -- is grouped under an entry named by the host it ran on, so no
    engine is dropped from the document for want of a declaration.
    """
    for candidate in (registration.server, registration.host):
        if not candidate:
            continue
        for spelling in (candidate, host_name(candidate)):
            if spelling in index:
                return index[spelling]
    return registration.host


def server_for_registration(
    registration: ServeRegistration, servers: Sequence[SiteServerConfig]
) -> SiteServerConfig | None:
    """Return the declared server a registration belongs to, or ``None``.

    This is the one owner of "which declared server is this serve on", because
    a registration carries several spellings of its placement and a second
    implementation drifts from it. A registration may name its server by
    declaration name, or carry only the host it ran on, spelled with or without
    its cluster and domain components: ``gpu-0004``, ``98dci4-gpu-0004``,
    ``98dci4-gpu-0004.iter.org`` and the declared name all resolve to the same
    server. A name the site does not declare falls
    back to the host, so renaming a server does not lose the serve running on
    it, and a host the site does not declare resolves to ``None`` -- the engine
    is still published, under its host, but there is no declaration to place a
    replacement on.
    """
    key = _server_key(registration, _server_index(servers))
    for server in servers:
        if server.name == key:
            return server
    return None


@dataclass(frozen=True, slots=True)
class ServeRegistration:
    """Resolved identity written by one serving allocation."""

    model_id: str
    host: str
    port: int
    job_id: str
    accelerator_count: int
    checkpoint_precision: str
    accelerator_family: str
    server: str = ""
    held: bool = False
    #: The checkpoint this serve loaded, as ``<hf_repo>@<revision>``. The served
    #: name stays stable across a rotation, so the name alone does not say which
    #: weights answered; this field does. A profile whose weights are not pinned
    #: to a revision still names the repository, writing ``unpinned`` in place of
    #: the commit, so an absent pin is visible rather than guessed. ``None`` is a
    #: record written before this field existed, which a reader reports as
    #: unknown rather than backfilling.
    checkpoint: str | None = None

    @property
    def engine_id(self) -> str:
        """Identity of the engine this allocation serves: host short name and port."""
        return _engine_id(self.host, self.port)

    def __post_init__(self) -> None:
        if not isinstance(self.held, bool):
            raise ValueError("held must be a boolean")
        for name in (
            "model_id",
            "host",
            "job_id",
            "checkpoint_precision",
            "accelerator_family",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not _SAFE_JOB_ID.fullmatch(self.job_id):
            raise ValueError("job_id contains characters unsafe for a record name")
        # Absent server names are accepted: a record written before a site
        # declared its servers names no server, and reading it must not fail.
        if not isinstance(self.server, str):
            raise ValueError("server must be text")
        if any(
            ord(character) < 32 or ord(character) == 127 for character in self.server
        ):
            raise ValueError("server contains control characters")
        # Absent checkpoints are accepted for the same reason absent server names
        # are: a record written before the field existed names none, and reading
        # it must not fail. A checkpoint that IS present must name something.
        if self.checkpoint is not None and (
            not isinstance(self.checkpoint, str) or not self.checkpoint.strip()
        ):
            raise ValueError("checkpoint must be non-empty text when present")
        if self.checkpoint is not None and any(
            ord(character) < 32 or ord(character) == 127
            for character in self.checkpoint
        ):
            raise ValueError("checkpoint contains control characters")
        if not isinstance(self.port, int) or isinstance(self.port, bool):
            raise ValueError("port must be an integer")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if (
            not isinstance(self.accelerator_count, int)
            or isinstance(self.accelerator_count, bool)
            or self.accelerator_count < 1
        ):
            raise ValueError("accelerator_count must be a positive integer")

    @property
    def origin(self) -> str:
        """Direct HTTP origin reported by this allocation."""
        return f"http://{self.host}:{self.port}"


@dataclass(frozen=True, slots=True)
class RegistrationRead:
    """Records reconciled against job liveness, but not endpoint readiness."""

    current: tuple[ServeRegistration, ...]
    stale: tuple[ServeRegistration, ...]


@dataclass(frozen=True, slots=True)
class PublishedEndpoint:
    """One anonymously reachable engine exposed to standalone launchers."""

    model_id: str
    host: str
    port: int
    accelerator_family: str
    accelerator_count: int
    checkpoint_precision: str
    max_context: int

    def __post_init__(self) -> None:
        for name in (
            "model_id",
            "host",
            "accelerator_family",
            "checkpoint_precision",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
            if any(ord(character) < 32 or ord(character) == 127 for character in value):
                raise ValueError(f"{name} contains control characters")
        if not isinstance(self.port, int) or isinstance(self.port, bool):
            raise ValueError("port must be an integer")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        validate_catalog_metadata(
            {
                self.model_id: {
                    "accelerator_family": self.accelerator_family,
                    "accelerator_count": self.accelerator_count,
                    "checkpoint_precision": self.checkpoint_precision,
                }
            }
        )
        if (
            not isinstance(self.max_context, int)
            or isinstance(self.max_context, bool)
            or self.max_context < 1
        ):
            raise ValueError("max_context must be a positive integer")

    @property
    def origin(self) -> str:
        """Direct HTTP origin for this engine."""
        return f"http://{self.host}:{self.port}"

    @property
    def engine_id(self) -> str:
        """Identity of this engine: host short name and port."""
        return _engine_id(self.host, self.port)


@dataclass(frozen=True, slots=True)
class PublishedServer:
    """One server and the engines on it, as the document reports them.

    It is the site's declaration rather than a summary of its engines: a
    declared server appears whether or not anything is running on it, with the
    accelerators and card count it declares, and an empty ``engines`` list says
    so. ``accelerator_family`` and ``accelerator_count`` are ``None`` where the
    site declares neither, which is what an unconfigured site's single entry
    does: both are properties of the node, an engine is one serve placed on it,
    and a serve's own family and count are reported on that engine. Neither is
    filled in from a default or from a serve. ``power_cap_watts`` and
    ``reservation_groups`` are carried because they are declared here and read
    from this document, not from the site configuration.
    """

    name: str
    host: str
    accelerator_family: str | None
    accelerator_count: int | None
    power_cap_watts: int | None
    reservation_groups: tuple[str, ...]
    engines: tuple[str, ...]


class EndpointDocument(tuple):
    """The accepted endpoints, carrying the groupings they were built from.

    It is a tuple of endpoints so every reader that wants only the engines is
    unchanged, and it carries the servers array and the checkpoints map beside
    them. One builder produces all three, because a grouping computed somewhere
    else would disagree with the engines it claims to group.

    ``checkpoints`` maps an engine id to the checkpoint that engine loaded, as
    ``<hf_repo>@<revision>``. It is a top-level map rather than a field on the
    engine entry because a standalone launcher validates an entry against a
    fixed key set and fails closed on any it does not know: an unfamiliar entry
    field takes the whole catalog down for every consumer, while an unfamiliar
    top-level key is ignored. An engine whose registration carries no checkpoint
    is absent from the map, which a reader reports as unknown rather than
    guesses.
    """

    servers: tuple[PublishedServer, ...]
    checkpoints: dict[str, str]

    def __new__(
        cls,
        endpoints: Sequence[PublishedEndpoint] = (),
        servers: Sequence[PublishedServer] = (),
        checkpoints: Mapping[str, str] | None = None,
    ) -> EndpointDocument:
        document = super().__new__(cls, endpoints)
        document.servers = tuple(servers)
        document.checkpoints = dict(checkpoints or {})
        return document


@dataclass(frozen=True, slots=True)
class PublishedOrigin:
    """One anonymously reachable candidate for multi-release routing."""

    host: str
    port: int

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must be a non-empty string")
        if any(ord(character) < 32 or ord(character) == 127 for character in self.host):
            raise ValueError("host contains control characters")
        if not isinstance(self.port, int) or isinstance(self.port, bool):
            raise ValueError("port must be an integer")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")

    @property
    def origin(self) -> str:
        """Direct HTTP origin for this routing candidate."""
        return f"http://{self.host}:{self.port}"


def state_home() -> Path:
    """The operator's state directory: ``XDG_STATE_HOME`` or ``~/.local/state``."""
    state = os.environ.get("XDG_STATE_HOME")
    return Path(state) if state else Path.home() / ".local" / "state"


def registration_directory() -> Path:
    """Return the shared per-serve registry directory.

    The registry is operator state, so it lives under the operator's home state
    directory rather than in the project data tree. A registry kept beside the
    model store went with that store when it was removed, and the next publish
    then found nothing to name and wrote an empty endpoint document over one
    naming a live engine. Resolving it here rather than from a site base keeps
    one spelling for every writer and reader: the serve script records it, the
    router publishes from it, and the CLI reads it back.
    """
    return state_home() / "ambix" / "serve-registry"


def _record_path(directory: Path, job_id: str) -> Path:
    if not _SAFE_JOB_ID.fullmatch(job_id):
        raise ValueError("job_id contains characters unsafe for a record name")
    return directory / f"{job_id}.json"


def write_registration(registration: ServeRegistration, directory: str | Path) -> Path:
    """Write launch identity without changing an existing admission decision."""
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = _record_path(target_dir, registration.job_id)
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            previous = ServeRegistration(**json.loads(target.read_text()))
            registration = replace(registration, held=previous.held)
        return _write_registration(registration, target_dir)


def release_registration(job_id: str, directory: str | Path) -> Path:
    """Release a validated allocation; subsequent launch writes preserve release."""
    target_dir = Path(directory)
    target = _record_path(target_dir, job_id)
    with target.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registration = ServeRegistration(**json.loads(target.read_text()))
        if registration.job_id != job_id:
            raise ValueError("registration job id disagrees with its path")
        return _write_registration(replace(registration, held=False), target_dir)


def _write_registration(registration: ServeRegistration, target_dir: Path) -> Path:
    """Atomically publish a record while its caller holds the job's lock."""
    target = _record_path(target_dir, registration.job_id)
    payload = json.dumps(asdict(registration), sort_keys=True, separators=(",", ":"))
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_dir,
            prefix=f".{registration.job_id}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(payload)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, target)
        directory_fd = os.open(target_dir, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return target


def remove_registration(job_id: str, directory: str | Path) -> None:
    """Remove one registration; repeated cleanup is harmless."""
    _record_path(Path(directory), job_id).unlink(missing_ok=True)


def read_registrations(
    directory: str | Path,
    *,
    job_is_running: Callable[[str], bool],
) -> RegistrationRead:
    """Read valid records and split them by independently checked job liveness.

    Entries in ``current`` are still only candidates. A caller must probe each
    origin before treating it as an upstream. Malformed files are ignored so a
    damaged record cannot become a route.
    """
    target_dir = Path(directory)
    current: list[ServeRegistration] = []
    stale: list[ServeRegistration] = []
    if not target_dir.is_dir():
        return RegistrationRead((), ())
    for path in sorted(target_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                continue
            registration = ServeRegistration(**raw)
        except (
            OSError,
            TypeError,
            ValueError,
            json.JSONDecodeError,
        ):
            continue
        destination = current if job_is_running(registration.job_id) else stale
        destination.append(registration)

    def sort_key(record: ServeRegistration) -> tuple[str, int, str]:
        return record.model_id, record.accelerator_count, record.job_id

    return RegistrationRead(
        tuple(sorted(current, key=sort_key)), tuple(sorted(stale, key=sort_key))
    )


def _endpoint_from_catalog(
    registration: ServeRegistration, payload: object
) -> PublishedEndpoint:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError("endpoint catalog must contain a data list")
    matches = [
        item
        for item in payload["data"]
        if isinstance(item, dict) and item.get("id") == registration.model_id
    ]
    if len(matches) != 1:
        raise ValueError(
            "endpoint catalog must contain the registered model exactly once"
        )
    item = matches[0]
    # Topology is taken from the registration, which the serving allocation
    # writes from its own profile. That is the same launch-owned source the
    # vLLM catalog middleware reads out of AMBIX_VLLM_CATALOG_METADATA before
    # echoing it back through /v1/models, so reading it here loses no authority
    # and is not a client-side inference -- it just stops requiring every
    # engine to carry our own data back to us. An engine with no way to do so
    # (SGLang takes no middleware) is then routable on the same terms.
    #
    # Where a card DOES carry the block, it still has to agree. A disagreement
    # means the registration and the endpoint describe different serves, which
    # is exactly the integrity failure the check exists to catch; absence means
    # only that the engine has no channel for it.
    card_metadata = item.get("ambix")
    if card_metadata is not None:
        metadata = validate_catalog_metadata({registration.model_id: card_metadata})[
            registration.model_id
        ]
        if metadata["accelerator_count"] != registration.accelerator_count:
            raise ValueError("endpoint accelerator count disagrees with registration")
        if metadata["checkpoint_precision"] != registration.checkpoint_precision:
            raise ValueError(
                "endpoint checkpoint precision disagrees with registration"
            )
        if metadata["accelerator_family"] != registration.accelerator_family:
            raise ValueError("endpoint accelerator family disagrees with registration")
    parsed = urlsplit(registration.origin)
    if parsed.hostname is None or parsed.port is None:
        raise ValueError("registration origin is incomplete")
    return PublishedEndpoint(
        model_id=registration.model_id,
        host=parsed.hostname,
        port=parsed.port,
        accelerator_family=registration.accelerator_family,
        accelerator_count=registration.accelerator_count,
        checkpoint_precision=registration.checkpoint_precision,
        max_context=item.get("max_model_len"),
    )


def build_endpoint_document(
    registrations: Sequence[ServeRegistration],
    *,
    fetch_catalog: Callable[[str], object],
    servers: Sequence[SiteServerConfig] = (),
) -> EndpointDocument:
    """Probe registrations anonymously and retain complete live endpoints.

    Two engines serving one model both publish, because that is what a second
    server is for; what is deduplicated is the engine, so a restarted job on
    the same engine still replaces its predecessor.

    ``servers`` is the site's declaration, passed in by the caller rather than
    read from the configuration here: every declared server appears in the
    document's servers array whether or not an engine is running on it, and the
    running engines are grouped under the server their registration names.

    Each engine's checkpoint is carried out to the document's top-level map,
    keyed by engine id, because an entry cannot hold it: a standalone launcher
    validates an entry against a fixed key set and fails closed on an unfamiliar
    field, so an added entry key would take the catalog down for every consumer,
    while an added top-level key passes unread.
    """
    endpoints: list[PublishedEndpoint] = []
    # engine id -> (endpoint, the job id that registered it, its server)
    seen_engines: dict[str, tuple[PublishedEndpoint, str, SiteServerConfig | None]] = {}
    # engine id -> the checkpoint that engine loaded, or None where its
    # registration carries none; absent keys are dropped before publishing.
    checkpoints: dict[str, str | None] = {}
    for registration in registrations:
        if registration.held:
            continue
        try:
            endpoint = _endpoint_from_catalog(
                registration, fetch_catalog(registration.origin)
            )
        except (OSError, TypeError, ValueError) as error:
            # Say why. Dropping a registration silently is how a whole routing
            # lane can go unserviceable while every symptom points elsewhere:
            # the document simply comes back short, callers see "no endpoints",
            # and the reason is nowhere. Measured 2026-09-14 -- six runs across
            # four sessions failed against a model id that looked wrong, when
            # the endpoint had been dropped here for missing metadata.
            _LOGGER.warning(
                "dropping registration %s (job %s) at %s: %s",
                registration.model_id,
                registration.job_id,
                registration.origin,
                error,
            )
            continue
        server = server_for_registration(registration, servers)
        engine = endpoint.engine_id
        prior = seen_engines.get(engine)
        if prior is not None:
            previous, previous_job, previous_server = prior
            # Two registrations describing one engine is almost always a dead
            # job whose successor took the port it released: both probe the one
            # live serve, so both look current. Resolve to the later job rather
            # than refusing, and never abort the build -- raising here empties
            # the document for EVERY engine, so one stale file takes the whole
            # routing lane down while the serve it names is answering.
            newer = registration.job_id > previous_job
            keep = endpoint if newer else previous
            keep_job = registration.job_id if newer else previous_job
            keep_server = server if newer else previous_server
            _LOGGER.warning(
                "duplicate registrations publish engine %s at %s and %s; "
                "keeping job %s",
                engine,
                previous.origin,
                endpoint.origin,
                keep_job,
            )
            endpoints[endpoints.index(previous)] = keep
            seen_engines[engine] = (keep, keep_job, keep_server)
            if newer:
                checkpoints[engine] = registration.checkpoint
            continue
        endpoints.append(endpoint)
        seen_engines[engine] = (endpoint, registration.job_id, server)
        checkpoints[engine] = registration.checkpoint
    ordered = tuple(
        sorted(endpoints, key=lambda endpoint: (endpoint.model_id, endpoint.engine_id))
    )
    return EndpointDocument(
        ordered,
        _published_servers(ordered, seen_engines, servers),
        {
            engine: loaded
            for engine, loaded in checkpoints.items()
            if loaded is not None
        },
    )


def _published_servers(
    endpoints: Sequence[PublishedEndpoint],
    seen_engines: dict[str, tuple[PublishedEndpoint, str, SiteServerConfig | None]],
    servers: Sequence[SiteServerConfig],
) -> tuple[PublishedServer, ...]:
    """Report every declared server, with the engines grouped under each.

    The declaration is the authority for a declared server's host, accelerator
    family and card count: a serve may take fewer cards than its node has, so
    an engine is not a reading of the node it places on, and neither is any
    other engine. A family and a card count are published only where the site
    declares them; otherwise they are unknown, and the engine's own values stay
    on that engine's endpoint rather than being promoted to statements about
    the node.

    A server the site does not declare still appears, under the host its
    registration ran on, so an engine is never dropped from the document for
    want of a declaration. Nothing declares that host, so its family and count
    are unknown too, for the same reason. Declared servers keep declaration
    order and the remaining entries follow, sorted by name.
    """
    grouped: dict[str, list[PublishedEndpoint]] = {}
    for endpoint in endpoints:
        server = seen_engines[endpoint.engine_id][2]
        # An engine with no declared server groups under the host it ran on,
        # which is the name its own row carries below.
        name = server.name if server is not None else endpoint.host
        grouped.setdefault(name, []).append(endpoint)
    published: list[PublishedServer] = []
    for server in servers:
        engines = sorted(grouped.get(server.name, ()), key=lambda item: item.engine_id)
        published.append(
            PublishedServer(
                name=server.name,
                host=server.host,
                accelerator_family=server.accelerator_family,
                accelerator_count=server.accelerator_count,
                power_cap_watts=server.power_cap_watts,
                reservation_groups=tuple(server.reservation_groups),
                engines=tuple(endpoint.engine_id for endpoint in engines),
            )
        )
    declared_names = {server.name for server in servers}
    for name in sorted(set(grouped) - declared_names):
        engines = sorted(grouped[name], key=lambda item: item.engine_id)
        first = engines[0]
        published.append(
            PublishedServer(
                name=name,
                host=first.host,
                accelerator_family=None,
                accelerator_count=None,
                power_cap_watts=None,
                reservation_groups=(),
                engines=tuple(endpoint.engine_id for endpoint in engines),
            )
        )
    return tuple(published)


def write_endpoint_document(
    endpoints: Sequence[PublishedEndpoint],
    path: str | Path,
    *,
    routing_origins: Sequence[PublishedOrigin] = (),
) -> Path:
    """Atomically publish launcher endpoints as a world-readable document."""
    target = Path(path)
    missing_parents: list[Path] = []
    parent = target.parent
    while not parent.exists():
        missing_parents.append(parent)
        parent = parent.parent
    for directory in reversed(missing_parents):
        directory.mkdir(mode=0o755)
        directory.chmod(0o755)

    payload = json.dumps(
        {
            "endpoints": [asdict(endpoint) for endpoint in endpoints],
            "routing_origins": [asdict(origin) for origin in routing_origins],
            "servers": [
                asdict(server) for server in getattr(endpoints, "servers", ())
            ],
            "checkpoints": dict(getattr(endpoints, "checkpoints", {})),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(payload)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.chmod(temporary_path, 0o644)
        os.replace(temporary_path, target)
        directory_fd = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return target


def read_endpoint_document(path: str | Path) -> tuple[PublishedEndpoint, ...]:
    """Read a complete endpoint document, rejecting the whole malformed file."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"endpoint document is unreadable: {error}") from error
    if not isinstance(payload, dict) or not isinstance(payload.get("endpoints"), list):
        raise ValueError("endpoint document must contain an endpoints list")
    try:
        endpoints = tuple(PublishedEndpoint(**entry) for entry in payload["endpoints"])
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"endpoint document contains an invalid entry: {error}"
        ) from error
    if not endpoints:
        raise ValueError("endpoint document contains no endpoints")
    # Engines are unique; model ids are not, because a pool of more than one
    # engine repeats its model id by design.
    engine_ids = [endpoint.engine_id for endpoint in endpoints]
    if len(engine_ids) != len(set(engine_ids)):
        raise ValueError("endpoint document repeats an engine")
    return endpoints


def publish_endpoint_document(
    registrations: Sequence[ServeRegistration],
    path: str | Path,
    *,
    fetch_catalog: Callable[[str], object],
    servers: Sequence[SiteServerConfig] = (),
    routing_origins: Sequence[PublishedOrigin] = (),
) -> Path:
    """Build and atomically write the current anonymous endpoint document."""
    return write_endpoint_document(
        build_endpoint_document(
            registrations, fetch_catalog=fetch_catalog, servers=servers
        ),
        path,
        routing_origins=routing_origins,
    )


@dataclass(frozen=True, slots=True)
class PublishResult:
    """What a registry publish did, and why it did nothing when it did not.

    ``path`` is the document written, or ``None`` when an existing document was
    kept. ``reason`` states why it was kept, so a job log records the decision
    rather than only its absence.
    """

    path: Path | None
    reason: str | None = None


def _document_names_releases(path: str | Path) -> bool:
    """Whether the endpoint document at ``path`` names at least one engine."""
    try:
        return bool(read_endpoint_document(path))
    except (OSError, ValueError):
        return False


def publish_registrations(
    directory: str | Path,
    output: str | Path,
    *,
    running_jobs: Sequence[str],
    fetch_catalog: Callable[[str], object],
    servers: Sequence[SiteServerConfig] = (),
    routing_origins_for: Callable[
        [Sequence[PublishedEndpoint]], Sequence[PublishedOrigin]
    ]
    | None = None,
    released_jobs: Sequence[str] = (),
    keep_unlisted_records: bool = False,
) -> PublishResult:
    """Publish the endpoint document from the registry, guarding an empty read.

    A registry that holds no registration while a serve job is running is not
    evidence that nothing is served. It is what a lost, relocated or
    not-yet-migrated registry looks like, and a publish taken at that moment
    replaces a document naming a live engine with an empty one -- the failure
    that left the router advertising no upstream after the registry tree it
    lived in was removed. Such a document is therefore kept and the reason
    reported.

    ``released_jobs`` names allocations whose records this publish is entitled
    to see empty: a serve's own exit removes its record and then republishes,
    and that job is still in the scheduler's running set at that moment. Its
    release is what separates "this lane has just stopped" from "this registry
    has been lost", and only the caller knows which it is doing.
    """
    live = set(running_jobs) - set(released_jobs)
    # A scheduler query that returns nothing cannot distinguish an idle lane
    # from a failed listing, so it is never read as "every job is dead": the
    # records are retained and the origin probe decides. A caller that keeps
    # every record does the same for a listing that missed one.
    job_is_running = (
        (lambda _: True)
        if keep_unlisted_records or not live
        else (lambda job_id: job_id in live)
    )
    registrations = read_registrations(directory, job_is_running=job_is_running).current
    if not registrations and live and _document_names_releases(output):
        return PublishResult(
            None,
            (
                f"registry {directory} holds no registration while serve job(s) "
                f"{', '.join(sorted(live))} are running; keeping the endpoint "
                f"document at {output} rather than replacing it with an empty one"
            ),
        )
    endpoints = build_endpoint_document(
        registrations, fetch_catalog=fetch_catalog, servers=servers
    )
    origins = tuple(routing_origins_for(endpoints)) if routing_origins_for else ()
    return PublishResult(
        write_endpoint_document(endpoints, output, routing_origins=origins)
    )


@dataclass(frozen=True, slots=True)
class RebuildResult:
    """What a registry rebuild wrote, and what it left as it found it.

    ``written`` and ``unchanged`` are record paths; a second rebuild of an
    unchanged scheduler read reports the same records under ``unchanged`` rather
    than rewriting them, so an operator can tell a no-op from a repair.
    ``skipped`` names serve jobs the rebuild could not turn into a record, such
    as a profile this repository no longer ships. ``snapshot`` is the dated copy
    written beside the registry, or ``None`` when none could be written.
    """

    written: tuple[Path, ...] = ()
    unchanged: tuple[Path, ...] = ()
    skipped: tuple[str, ...] = ()
    snapshot: Path | None = None


def snapshot_path(directory: str | Path, *, today: date | None = None) -> Path:
    """The dated copy of one registry, written beside the registry directory.

    The registry is operator state under home. A copy dated by the day it was
    taken sits beside the live directory so a lost or damaged registry can be
    compared against what it held, without putting the copy inside a tree that
    is replaced as a whole.
    """
    day = today or date.today()
    return Path(directory).parent / f"serve-registry-{day.isoformat()}.json"


def registration_from_scheduler_job(
    job: Mapping[str, str],
    *,
    profile_for: Callable[[str], object] | None = None,
    servers: Sequence[SiteServerConfig] = (),
) -> ServeRegistration | None:
    """Build the record a running serve would have written, from its job alone.

    The scheduler row carries the identity a record cannot lose: the job id, the
    node the allocation landed on, the GPU count it holds, and the port its
    comment declares. Everything else about the serve is the committed profile's
    to state, which is why this reads the profile rather than guessing. A row
    that is not a running serve (a router, a download, a pending job) returns
    ``None``, as does one whose profile this repository no longer ships.
    """
    from imas_ambix.agent.cli import _allocated_gpus, _job_node, _serve_port

    if job.get("state") != "RUNNING":
        return None
    port = _serve_port(job.get("comment", ""))
    node = _job_node(job)
    job_id = job.get("jobid", "").strip()
    if port is None or node is None or not job_id:
        return None
    if profile_for is None:
        from imas_ambix.agent.profile import load_profile as profile_for
    try:
        profile = profile_for(job.get("name", ""))
    except (OSError, ValueError):
        return None
    placement = next(
        (server for server in servers if host_name(server.host) == host_name(node)),
        None,
    )
    # A profile that declares a closed set of topologies for a server is not
    # asked for a card count it does not describe; its base sizing is a better
    # record than refusing the job outright.
    with contextlib.suppress(AttributeError, ValueError):
        profile = profile.for_gpus(
            _allocated_gpus(job.get("gres", "")) or profile.slurm.gpus,
            placement.name if placement is not None else None,
        )
    accelerator_count = _allocated_gpus(job.get("gres", "")) or profile.slurm.gpus
    if not isinstance(accelerator_count, int) or accelerator_count < 1:
        return None
    from imas_ambix.agent.slurm import _SITE_ENGINE_ACCELERATOR_FAMILY

    family = (
        placement.accelerator_family
        if placement is not None and placement.accelerator_family
        else _SITE_ENGINE_ACCELERATOR_FAMILY
    )
    return ServeRegistration(
        model_id=profile.model.served_name,
        host=node,
        port=port,
        job_id=job_id,
        accelerator_count=accelerator_count,
        checkpoint_precision=profile.model.checkpoint_precision or "unknown",
        accelerator_family=family,
        server=placement.name if placement is not None else "",
        checkpoint=(
            f"{profile.model.hf_repo}@{profile.model.revision or 'unpinned'}"
        ),
    )


def rebuild_registrations(
    jobs: Sequence[Mapping[str, str]],
    directory: str | Path,
    *,
    servers: Sequence[SiteServerConfig] = (),
    profile_for: Callable[[str], object] | None = None,
    today: date | None = None,
) -> RebuildResult:
    """Rebuild the registry from the scheduler's record of the running serves.

    Every running serve job becomes the record its own launch would have
    written, so a registry lost with a reclaimed tree is recovered from what is
    still running rather than from a backup that may not exist. A record already
    present and equal to the rebuilt one is left untouched, so a refresh after
    the first rebuild is a no-op. Records the schedule does not explain are not
    removed: a serve that has only just left the queue would otherwise lose the
    record its successor has not yet replaced.

    The rebuild also writes a dated copy of the rebuilt state beside the
    registry, so the operator state has a second reading that does not live
    inside the directory a repair replaces.
    """
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    unchanged: list[Path] = []
    skipped: list[str] = []
    rebuilt: dict[str, dict[str, object]] = {}
    for job in jobs:
        registration = registration_from_scheduler_job(
            job, profile_for=profile_for, servers=servers
        )
        if registration is None:
            if job.get("comment", "").startswith("ambix-serve;"):
                skipped.append(str(job.get("jobid", "") or "?"))
            continue
        target = _record_path(target_dir, registration.job_id)
        existing: ServeRegistration | None = None
        if target.exists():
            try:
                raw = json.loads(target.read_text(encoding="utf-8"))
                existing = ServeRegistration(**raw)
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                existing = None
        if existing is not None:
            registration = replace(registration, held=existing.held)
        rebuilt[registration.job_id] = asdict(registration)
        if existing == registration:
            unchanged.append(target)
            continue
        write_registration(registration, target_dir)
        written.append(target)
    snapshot = _write_snapshot(target_dir, rebuilt, today=today)
    return RebuildResult(
        tuple(written), tuple(unchanged), tuple(skipped), snapshot
    )


def _write_snapshot(
    directory: Path, records: Mapping[str, dict[str, object]], *, today: date | None
) -> Path | None:
    """Write the dated registry copy when its content differs from the last one."""
    path = snapshot_path(directory, today=today)
    text = json.dumps(
        {"records": {key: records[key] for key in sorted(records)}},
        sort_keys=True,
        indent=2,
    )
    text += "\n"
    try:
        if path.exists() and path.read_text(encoding="utf-8") == text:
            return path
    except OSError:
        pass
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(text.encode("utf-8"))
            temporary.flush()
            os.fsync(temporary.fileno())
        os.chmod(temporary_path, 0o600)
        os.replace(temporary_path, path)
    except OSError:
        return None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return path


def published_router_origin(path: str | Path) -> str | None:
    """The router's address as the endpoint document at ``path`` publishes it.

    This is how a consumer finds the router: the router's job republishes the
    document when it starts answering and when it exits, so the address
    follows the router to whichever node the scheduler placed it on. None
    when the document is unreadable or names no router, or names several, in
    which case there is no single address to hand back.
    """
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    origins = payload.get("routing_origins") if isinstance(payload, dict) else None
    if not isinstance(origins, list) or len(origins) != 1:
        return None
    entry = origins[0]
    if not isinstance(entry, dict):
        return None
    host, port = entry.get("host"), entry.get("port")
    if not isinstance(host, str) or not host or not isinstance(port, int):
        return None
    return f"http://{host}:{port}"


def discover_routing_origins(
    endpoints: Sequence[PublishedEndpoint], jobs: Sequence[dict[str, str]]
) -> tuple[PublishedOrigin, ...]:
    """Qualify scheduler-discovered routers against every published release."""
    from imas_ambix.agent.cli import (
        _SERVE_COMMENT_PREFIX,
        _job_node,
        _probe_endpoint,
        _serve_port,
    )

    required_models = {endpoint.model_id for endpoint in endpoints}
    if not required_models:
        return ()
    origins: list[PublishedOrigin] = []
    seen_origins: set[str] = set()
    for job in jobs:
        comment = job.get("comment", "")
        if job.get("state") != "RUNNING" or not comment.startswith(
            _ROUTER_COMMENT_PREFIX
        ):
            continue
        node = _job_node(job)
        port = _serve_port(
            _SERVE_COMMENT_PREFIX + comment.removeprefix(_ROUTER_COMMENT_PREFIX)
        )
        if node is None or port is None:
            continue
        origin = f"http://{node}:{port}"
        if origin in seen_origins:
            continue
        probe = _probe_endpoint(origin, None)
        if probe.readiness != "ready":
            continue
        available_models = {model.model_id for model in probe.models}
        if not required_models.issubset(available_models):
            continue
        origins.append(PublishedOrigin(host=node, port=port))
        seen_origins.add(origin)
    return tuple(sorted(origins, key=lambda item: (item.host, item.port)))


def _fetch_anonymous_catalog(origin: str) -> object:
    """Fetch one engine catalog without credentials or ambient proxies."""
    import urllib.error
    import urllib.request

    class RejectRedirects(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, request, fp, code, message, headers, new_url):
            raise urllib.error.HTTPError(
                request.full_url,
                code,
                "endpoint redirect refused",
                headers,
                fp,
            )

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}), RejectRedirects()
    )
    request = urllib.request.Request(f"{origin}/v1/models", method="GET")
    with opener.open(request, timeout=5) as response:
        if not 200 <= response.status < 300:
            raise OSError(f"endpoint returned HTTP {response.status}")
        return json.load(response)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage one serve registration")
    subparsers = parser.add_subparsers(dest="command", required=True)
    write = subparsers.add_parser("write")
    write.add_argument("--directory", required=True)
    write.add_argument("--model-id", required=True)
    write.add_argument("--host", required=True)
    write.add_argument("--port", required=True, type=int)
    write.add_argument("--job-id", required=True)
    write.add_argument("--accelerator-count", required=True, type=int)
    write.add_argument("--checkpoint-precision", required=True)
    write.add_argument("--accelerator-family", required=True)
    write.add_argument("--server", default="")
    write.add_argument("--checkpoint", default=None)
    write.add_argument("--held", action="store_true")
    release = subparsers.add_parser("release")
    release.add_argument("--directory", required=True)
    release.add_argument("--job-id", required=True)
    remove = subparsers.add_parser("remove")
    remove.add_argument("--directory", required=True)
    remove.add_argument("--job-id", required=True)
    publish = subparsers.add_parser("publish")
    publish.add_argument("--directory")
    publish.add_argument("--output")
    # The allocation whose record this publish is entitled to find absent. A
    # serve removes its own record and then republishes, and the job is still
    # listed as running while that happens.
    publish.add_argument("--released-job-id", action="append", default=[])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the generated-job registration helper."""
    args = _parser().parse_args(argv)
    if args.command == "write":
        write_registration(
            ServeRegistration(
                model_id=args.model_id,
                host=args.host,
                port=args.port,
                job_id=args.job_id,
                accelerator_count=args.accelerator_count,
                checkpoint_precision=args.checkpoint_precision,
                accelerator_family=args.accelerator_family,
                server=args.server,
                checkpoint=args.checkpoint,
                held=args.held,
            ),
            args.directory,
        )
    elif args.command == "release":
        release_registration(args.job_id, args.directory)
    elif args.command == "remove":
        remove_registration(args.job_id, args.directory)
    else:
        from imas_ambix.agent.cli import _running_jobs
        from imas_ambix.agent.profile import SiteConfig

        site = SiteConfig.from_env()
        directory = args.directory or registration_directory()
        output = args.output or site.endpoint_document
        # Ask the scheduler which jobs are alive rather than assuming all of
        # them are. A registration outliving its job is how the published
        # catalog comes to name a serve that is gone, or to collide with the
        # successor that took its port. If the query itself fails it returns
        # nothing, which must not be read as "every job is dead" -- that would
        # publish an empty document over a healthy lane, so fall back to
        # retaining the records and let the origin probe decide.
        jobs = _running_jobs(site)
        result = publish_registrations(
            directory,
            output,
            running_jobs=[job["jobid"] for job in jobs],
            fetch_catalog=_fetch_anonymous_catalog,
            servers=site.declared_servers,
            routing_origins_for=lambda endpoints: discover_routing_origins(
                endpoints, jobs
            ),
            released_jobs=args.released_job_id,
        )
        if result.reason is not None:
            print(f"warning: {result.reason}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
