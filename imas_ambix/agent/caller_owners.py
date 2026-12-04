"""Which account owns each open connection to the router.

The request record names a caller by whatever it reported about itself and, when
it reported nothing, by the peer address and client library it came from. An
address is not an identity: every session on a shared login node reaches the
router from the same peer address, so a request that carries no account is
indistinguishable from every other one on that host.

The host that opened the connection already knows whose process holds it. Linux
publishes, for every TCP socket, the owning user's numeric id in the same table
that lists its endpoints -- ``/proc/net/tcp`` and ``/proc/net/tcp6`` -- and that
table is readable without privilege. So for each client host this account can
read, one short read of the table gives the owner of every open connection to
the router, keyed by the connection's own source address and port. The router
records that source as ``host:port`` in each request's ``caller_hint``, so the
two join exactly, without asking the caller anything.

**This maps connections, not people.**
The table names the account that owns the local socket, so the same contract
that governs a declared identity governs this one: it attributes load, and it
authenticates nobody. A connection relayed through an SSH tunnel, a proxy, or
another account's process is named by whatever owns the socket on the host that
was read, which is the truth about that socket and not necessarily about the
process that wrote the request.

**A host that cannot be read is a stated fact, never an absence.** A host is
read with one bounded command -- the local table directly, or ``cat`` of the
same files over SSH with a connect and run timeout -- and a read that fails,
times out or returns nothing names its reason. The map carries every configured
host with that resolution, so a reader can tell "this host's callers are unknown
in fact" from "this host had no connection open".

**The map expires.** A socket's owner changes only when the socket closes and a
new one is opened, so each page records the instant it was read and how long it
stands for; a reader older than that lifetime treats the whole page as absent
rather than serving an owner whose connection may already have been replaced.
An expired page answers ``stale`` and the callers it would have named read
``unknown``.

**The map and the callers document are private.** They carry account names, so
both are written mode 0600 under this account's state home, and no name from
them is ever copied into a published document, the repository, or a log line.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import socket
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: The owner a caller reads when no connection could be mapped to an account.
#: A row never carries a blank in its place: "unknown" is the stated result of
#: an absent, stale or unread page, which is a different fact from a name.
UNKNOWN_USER = "unknown"

#: How long a page of the map stands for. Three times the usual publication
#: cadence, so a single skipped cycle leaves the previous publication in force
#: while a run of missed refreshes lets it expire rather than serve owners of
#: connections that may already have closed.
DEFAULT_LIFE_SECONDS = 180.0

#: The bound on one host's read. A socket table is a few kilobytes and is
#: answered instantly on a reachable host, so a read this slow is a host that
#: will not answer and is recorded as unread rather than waited on.
DEFAULT_READ_TIMEOUT_SECONDS = 5.0

#: The files a host publishes its socket tables in.
SOCKET_TABLE_PATHS = ("/proc/net/tcp", "/proc/net/tcp6")

#: ``/proc/net/tcp`` state ``01``: the connection is established. Only an
#: established connection is an open call in flight; a socket still being
#: connected or already tearing down owns no request.
_STATE_ESTABLISHED = "01"

MAP_FILENAME = "caller-owners.json"
DOCUMENT_FILENAME = "callers.json"

#: The fields of one ``/proc/net/tcp`` row that this module reads, defined so
#: the position of the owner and endpoint columns is stated once.
_LOCAL_FIELD = 1
_REMOTE_FIELD = 2
_STATE_FIELD = 3
_UID_FIELD = 7
_MIN_FIELDS = 8


def state_directory() -> Path:
    """The directory the map and the callers document live in."""
    override = os.environ.get("XDG_STATE_HOME")
    root = Path(override).expanduser() if override else Path.home() / ".local/state"
    return root / "ambix"


def default_map_path() -> Path:
    """The map's path when no caller names one."""
    return state_directory() / MAP_FILENAME


def default_document_path() -> Path:
    """The callers document's path when no caller names one."""
    return state_directory() / DOCUMENT_FILENAME


def configured_hosts(environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """The client hosts to read, from ``AMBIX_AGENT_CALLER_HOSTS``.

    A comma-separated list, in the order given and with blanks dropped. An
    empty or unset value returns nothing, which leaves the choice of hosts to
    the caller -- the refresh command takes the hosts that appeared as clients
    in the request record when none is configured.
    """
    source = os.environ if environ is None else environ
    raw = source.get("AMBIX_AGENT_CALLER_HOSTS", "")
    return tuple(host.strip() for host in raw.split(",") if host.strip())


def parse_origin(origin: str) -> tuple[str, int]:
    """The host and port a router origin names.

    An origin is accepted with or without a scheme so a caller can paste either
    the published origin or a bare ``host:port``.
    """
    from urllib.parse import urlsplit

    candidate = origin.strip()
    if "://" not in candidate:
        candidate = f"http://{candidate}"
    parsed = urlsplit(candidate)
    if not parsed.hostname:
        raise ValueError(f"router origin names no host: {origin!r}")
    port = parsed.port
    if port is None:
        raise ValueError(f"router origin names no port: {origin!r}")
    return parsed.hostname, int(port)


def _decode_endpoint(token: str) -> tuple[str, int] | None:
    """One ``address:port`` token from a socket table, decoded to text and int.

    IPv4 endpoints are four bytes in host byte order, so the hex is reversed
    before it is read as an address. IPv6 endpoints are four 32-bit words, each
    little-endian, so the same reversal applies per word.
    """
    address, _, port = token.partition(":")
    if not address or not port:
        return None
    try:
        digits = bytes.fromhex(address)
        port_number = int(port, 16)
    except ValueError:
        return None
    if len(digits) == 4:
        decoded = str(ipaddress.IPv4Address(digits[::-1]))
    elif len(digits) == 16:
        words = b"".join(digits[index:index + 4][::-1] for index in range(0, 16, 4))
        decoded = str(ipaddress.IPv6Address(words))
    else:
        return None
    return decoded, port_number


def _user_name(uid: int) -> str:
    """The account name for a numeric owner id, or its digits when unmapped.

    A uid with no passwd entry is still a fact about the socket, so it is kept
    by its number rather than dropped or reported as unknown: dropping it would
    make the connection look like one nobody owns.
    """
    import pwd

    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def parse_socket_table(
    text: str,
    *,
    router_addresses: Iterable[str],
    router_port: int,
    resolve_user: Callable[[int], str] = _user_name,
) -> list[dict[str, Any]]:
    """Every open client connection to the router in one socket table.

    The result is one entry per established socket whose *remote* end is the
    router's address and port, keyed by the socket's own local address and the
    account that owns it. A socket whose local end is the router's listening
    address is the router's accepted side, not a client, and is left out -- so
    reading the router's own host never attributes its callers to the router's
    account. A connection to any other address is left out too: this map answers
    one question and a neighbouring SSH session is not an answer to it.
    """
    wanted = set(router_addresses)
    if not wanted or router_port <= 0:
        return []
    connections: list[dict[str, Any]] = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < _MIN_FIELDS:
            continue
        if not fields[0].endswith(":"):
            continue
        if fields[_STATE_FIELD] != _STATE_ESTABLISHED:
            continue
        local = _decode_endpoint(fields[_LOCAL_FIELD])
        remote = _decode_endpoint(fields[_REMOTE_FIELD])
        if local is None or remote is None:
            continue
        if remote[0] and remote[0] not in wanted:
            continue
        if remote[1] != router_port:
            continue
        if local[0] in wanted and local[1] == router_port:
            # The router's own listening or accepted socket: its owner is the
            # router, which says nothing about who is calling it.
            continue
        try:
            uid = int(fields[_UID_FIELD])
        except ValueError:
            continue
        connections.append(
            {"host": local[0], "port": local[1], "user": resolve_user(uid)}
        )
    return connections


def _machine_names() -> set[str]:
    """The names and addresses this machine answers to."""
    name = socket.gethostname()
    return {name, name.split(".")[0], socket.getfqdn()}


def _local_ipv4_addresses() -> set[str]:
    """The IPv4 addresses of this machine's own interfaces."""
    addresses: set[str] = set()
    for name in _machine_names():
        if not name:
            continue
        try:
            resolved = socket.getaddrinfo(name, None, socket.AF_INET)
        except OSError:
            continue
        addresses.update(entry[4][0] for entry in resolved)
    return addresses


def is_local_host(host: str) -> bool:
    """Whether *host* is this machine, so its table is read without SSH.

    Both the host's names and its addresses are accepted: a caller writes
    whatever the request record shows, which is usually the address, while an
    operator usually writes the node's name.
    """
    if host in _machine_names():
        return True
    return host in _local_ipv4_addresses()


def _local_text() -> tuple[str | None, str | None]:
    """Read a local host's socket tables: the text, or the reason it is unread."""
    parts: list[str] = []
    missing: list[str] = []
    for path in SOCKET_TABLE_PATHS:
        try:
            parts.append(Path(path).read_text(encoding="utf-8"))
        except OSError as error:
            missing.append(f"{path}: {error.strerror or error}")
    if not parts:
        return None, "no socket table on this host (" + "; ".join(missing) + ")"
    return "\n".join(parts), None


def _remote_text(
    host: str,
    *,
    timeout: float,
    run: Callable[..., subprocess.CompletedProcess[str]],
) -> tuple[str | None, str | None]:
    """Read a remote host's socket tables over SSH: the text, or the reason.

    One command per host, bounded by both the SSH connect timeout and the
    process timeout, and it is the reader's own short-lived child: when the
    timeout fires the process is killed before this returns, so nothing is left
    running after the cycle that asked for it.
    """
    command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=" + str(max(1, int(round(timeout)))),
        host,
        "cat /proc/net/tcp /proc/net/tcp6 2>/dev/null",
    ]
    try:
        completed = run(
            command, capture_output=True, text=True, timeout=timeout, check=False
        )
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout:g} s"
    except OSError as error:
        return None, f"ssh could not start: {error}"
    if completed.returncode != 0:
        lines = (completed.stderr or "").strip().splitlines()
        reason = lines[0] if lines else f"ssh exited {completed.returncode}"
        return None, reason[:200]
    if not completed.stdout.strip():
        return None, "the socket table came back empty"
    return completed.stdout, None


def read_host(
    host: str,
    *,
    router_addresses: Iterable[str],
    router_port: int,
    timeout: float = DEFAULT_READ_TIMEOUT_SECONDS,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    resolve_user: Callable[[int], str] = _user_name,
) -> dict[str, Any]:
    """One host's contribution to the map, read or refused with its reason."""
    addresses = set(router_addresses)
    if not addresses:
        return {
            "host": host,
            "state": "unread",
            "reason": "the router address did not resolve",
            "connections": [],
        }
    if is_local_host(host):
        text, reason = _local_text()
    else:
        text, reason = _remote_text(host, timeout=timeout, run=run)
    if text is None:
        return {
            "host": host,
            "state": "unread",
            "reason": reason or "the socket table could not be read",
            "connections": [],
        }
    connections = parse_socket_table(
        text,
        router_addresses=addresses,
        router_port=router_port,
        resolve_user=resolve_user,
    )
    return {
        "host": host,
        "state": "read",
        "reason": None,
        "connections": connections,
    }


def resolve_router(host: str) -> set[str]:
    """Every address the router's name answers on, as text."""
    addresses: set[str] = set()
    try:
        for entry in socket.getaddrinfo(host, None):
            addresses.add(entry[4][0])
    except OSError:
        return set()
    return addresses


def _instant(value: object) -> datetime | None:
    """A published instant, or None when it is absent or unparseable."""
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)
    except ValueError:
        return None


def refresh(
    hosts: Sequence[str],
    *,
    router_host: str,
    router_port: int,
    path: str | Path | None = None,
    now: datetime | None = None,
    life_seconds: float = DEFAULT_LIFE_SECONDS,
    timeout: float = DEFAULT_READ_TIMEOUT_SECONDS,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    resolve_user: Callable[[int], str] = _user_name,
) -> dict[str, Any]:
    """Read every configured host and write a fresh page of the map.

    The page is written atomically and mode 0600 before it is returned, so a
    reader either sees the previous page or this one and never a half-written
    file, and the account names it carries are readable only by this account.
    One socket has one owner, so a connection reported by two configured names
    that resolve to the same host is kept once.
    """
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    addresses = resolve_router(router_host)
    host_reports = [
        read_host(
            host,
            router_addresses=addresses,
            router_port=router_port,
            timeout=timeout,
            run=run,
            resolve_user=resolve_user,
        )
        for host in hosts
    ]
    connections: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for report in host_reports:
        for connection in report["connections"]:
            key = (connection["host"], connection["port"])
            if key in seen:
                continue
            seen.add(key)
            connections.append(connection)
    page: dict[str, Any] = {
        "state": "measured" if addresses else "unread",
        "refreshed_at": moment.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "life_seconds": float(life_seconds),
        "router": {"host": router_host, "port": int(router_port)},
        "hosts": [
            {
                "host": report["host"],
                "state": report["state"],
                "reason": report["reason"],
                "connections": len(report["connections"]),
            }
            for report in host_reports
        ],
        "connections": connections,
    }
    if not addresses:
        page["reason"] = "the router address did not resolve"
    write_private(Path(path) if path is not None else default_map_path(), page)
    return page


def write_document(path: str | Path | None, document: Mapping[str, Any]) -> Path:
    """Write a callers document beside the map, mode 0600, atomically."""
    target = Path(path) if path is not None else default_document_path()
    write_private(target, document)
    return target


def write_private(target: Path, payload: Mapping[str, Any]) -> None:
    """Write *payload* as private JSON via a temporary file and a rename."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(target.parent, 0o700)
    descriptor, temporary = tempfile.mkstemp(
        dir=str(target.parent), prefix=target.name + ".", suffix=".tmp"
    )
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(temporary, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


def read_map(
    path: str | Path | None = None, *, now: datetime | None = None
) -> dict[str, Any]:
    """The current page of the map, or the reason there is not one.

    ``state`` is ``measured`` for a page that stands, and otherwise names why
    it does not: ``absent`` when no page exists, ``unreadable`` when it cannot
    be parsed, ``stale`` when it was read longer ago than its own lifetime
    says, and ``unread`` when the refresh that wrote it could not reach the
    router. Only a ``measured`` page is used to name a caller.
    """
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    target = default_map_path() if path is None else Path(path)
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"state": "absent", "reason": "no caller-owner map"}
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return {"state": "unreadable", "reason": f"map unreadable: {error}"}
    if not isinstance(payload, dict):
        return {"state": "unreadable", "reason": "map is not an object"}
    refreshed = _instant(payload.get("refreshed_at"))
    if refreshed is None:
        return {"state": "unreadable", "reason": "map carries no read instant"}
    life = payload.get("life_seconds")
    if not isinstance(life, (int, float)) or isinstance(life, bool) or life <= 0:
        return {"state": "unreadable", "reason": "map carries no lifetime"}
    if payload.get("state") != "measured":
        return dict(payload)
    age = (moment - refreshed).total_seconds()
    if age > float(life):
        return {
            **payload,
            "state": "stale",
            "age_seconds": age,
            "reason": f"map is {age:.0f} s old; it stands for {float(life):.0f} s",
        }
    return {**payload, "age_seconds": age}


def client_hosts(
    rows: Iterable[Mapping[str, Any]], *, limit: int = 32
) -> tuple[str, ...]:
    """The distinct peer hosts a set of request rows came from, first seen first.

    This is how the refresh command chooses which hosts to read when none is
    configured: the record names the peer of every request, so the hosts that
    actually called are the ones worth reading. The order is first appearance,
    which puts a host that has been calling longest first, and the count is
    bounded so a busy lane cannot turn one refresh into an unbounded fan-out.
    """
    hosts: list[str] = []
    seen: set[str] = set()
    for row in rows:
        hint = str(row.get("caller_hint") or "")
        address, _, _ = hint.partition("|")
        host = address.rpartition(":")[0] or address
        if not host or host in seen:
            continue
        seen.add(host)
        hosts.append(host)
        if len(hosts) >= limit:
            break
    return tuple(hosts)


def owner_index(owners: Mapping[str, Any] | None) -> dict[tuple[str, int], str]:
    """The map's connections as one lookup from ``(host, port)`` to owner."""
    if not isinstance(owners, Mapping) or owners.get("state") != "measured":
        return {}
    index: dict[tuple[str, int], str] = {}
    for connection in owners.get("connections") or []:
        if not isinstance(connection, Mapping):
            continue
        host = connection.get("host")
        port = connection.get("port")
        user = connection.get("user")
        if not isinstance(host, str) or not isinstance(port, int):
            continue
        if isinstance(user, str) and user.strip():
            index[(host, port)] = user.strip()
    return index


def owner_for(
    owners: Mapping[str, Any] | None, host: str, port: int | None
) -> str | None:
    """The account that owns *host*'s connection on *port*, when the map names it.

    A lookup never crosses hosts: a port number is unique only within the host
    that allocated it, so a connection read on one host cannot name a caller on
    another, and this returns None rather than letting the two be confused.
    """
    if port is None:
        return None
    return owner_index(owners).get((host, port))


def host_report(owners: Mapping[str, Any] | None) -> dict[str, Any]:
    """The map's standing, in the shape a callers document publishes.

    Every configured host appears with its resolution, so a caller reading
    ``unknown`` beside a host can see from the same document whether that host
    was read and found nothing or could not be read at all.
    """
    if not isinstance(owners, Mapping):
        return {"state": "absent", "reason": "no caller-owner map"}
    report: dict[str, Any] = {
        "state": owners.get("state"),
        "refreshed_at": owners.get("refreshed_at"),
        "life_seconds": owners.get("life_seconds"),
        "age_seconds": (
            round(owners["age_seconds"], 1)
            if isinstance(owners.get("age_seconds"), (int, float))
            and not isinstance(owners.get("age_seconds"), bool)
            else None
        ),
        "hosts": owners.get("hosts") or [],
    }
    if owners.get("reason"):
        report["reason"] = owners["reason"]
    return report
