"""Tests for mapping an exact connection to the account that owns it.

Each fixture is a socket table written the way Linux writes it -- hex
``sl local_address rem_address st ... uid ...``, IPv4 byte-reversed within four
bytes and IPv6 within each 32-bit word -- so a decoded endpoint can be checked
by hand from the row in the test.
"""

from __future__ import annotations

import ipaddress
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from imas_ambix.agent import caller_owners, lane_callers

NOW = datetime(2026, 12, 4, 18, 40, 0, tzinfo=UTC)
ROUTER_ADDRESS = "10.154.84.246"
ROUTER_PORT = 18802
#: A peer address this workstation does not answer to, so a read of it goes
#: over the run handler rather than to the local socket table.
REMOTE_HOST = "10.154.99.54"


def _ipv4(address: str) -> str:
    return ipaddress.IPv4Address(address).packed[::-1].hex().upper()


def _ipv6(address: str) -> str:
    packed = ipaddress.IPv6Address(address).packed
    return b"".join(packed[at : at + 4][::-1] for at in range(0, 16, 4)).hex().upper()


def _socket_row(
    local: str,
    remote: str,
    *,
    uid: int = 39486,
    state: str = "01",
    inode: int = 1234567,
) -> str:
    return (
        f"  12: {local} {remote} {state} 00000000:00000000 00:00000000 "
        f"00000000 {uid:8d}        0 {inode} 1 0000000000000000 20 4 30 10 -1"
    )


def _table(*rows: str) -> str:
    header = (
        "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when "
        "retrnsmt   uid  timeout inode"
    )
    return "\n".join((header, *rows)) + "\n"


def _connection_row(
    host: str, port: int, *, uid: int = 39486, router: str = ROUTER_ADDRESS
) -> str:
    return _socket_row(
        f"{_ipv4(host)}:{port:04X}",
        f"{_ipv4(router)}:{ROUTER_PORT:04X}",
        uid=uid,
    )


def _names(uid: int) -> str:
    return {39486: "mcintos", 1000: "other"}.get(uid, str(uid))


def test_a_connection_to_the_router_maps_to_the_owner_of_its_socket() -> None:
    """One established client socket, named by the uid in its own row."""
    text = _table(_connection_row("10.154.7.54", 41234))

    connections = caller_owners.parse_socket_table(
        text,
        router_addresses={ROUTER_ADDRESS},
        router_port=ROUTER_PORT,
        resolve_user=_names,
    )

    assert connections == [
        {"host": "10.154.7.54", "port": 41234, "user": "mcintos"}
    ]


def test_a_connection_to_another_address_is_left_out() -> None:
    """An SSH session on the same host is not a connection to the router."""
    text = _table(
        _socket_row(
            f"{_ipv4('10.154.7.54')}:{41234:04X}", f"{_ipv4('10.0.0.1')}:{22:04X}"
        )
    )

    connections = caller_owners.parse_socket_table(
        text,
        router_addresses={ROUTER_ADDRESS},
        router_port=ROUTER_PORT,
        resolve_user=_names,
    )

    assert connections == []


def test_the_router_s_own_accepted_socket_names_no_client() -> None:
    """The router's side of the same connection is owned by the router."""
    text = _table(
        _socket_row(
            f"{_ipv4(ROUTER_ADDRESS)}:{ROUTER_PORT:04X}",
            f"{_ipv4('10.154.7.54')}:{41234:04X}",
            uid=1000,
        )
    )

    connections = caller_owners.parse_socket_table(
        text,
        router_addresses={ROUTER_ADDRESS},
        router_port=ROUTER_PORT,
        resolve_user=_names,
    )

    assert connections == []


def test_a_closed_socket_is_not_an_open_connection() -> None:
    """Only an established socket is a call in flight."""
    text = _table(
        _socket_row(
            f"{_ipv4('10.154.7.54')}:{41234:04X}",
            f"{_ipv4(ROUTER_ADDRESS)}:{ROUTER_PORT:04X}",
            state="06",
        )
    )

    connections = caller_owners.parse_socket_table(
        text,
        router_addresses={ROUTER_ADDRESS},
        router_port=ROUTER_PORT,
        resolve_user=_names,
    )

    assert connections == []


def test_an_ipv6_connection_is_decoded_from_its_own_word_order() -> None:
    """IPv6 addresses are four little-endian 32-bit words, not one byte string."""
    router = "2001:db8::10"
    text = _table(
        _socket_row(
            f"{_ipv6('fe80::1')}:{8080:04X}",
            f"{_ipv6(router)}:{ROUTER_PORT:04X}",
        )
    )

    connections = caller_owners.parse_socket_table(
        text,
        router_addresses={router},
        router_port=ROUTER_PORT,
        resolve_user=_names,
    )

    assert connections == [{"host": "fe80::1", "port": 8080, "user": "mcintos"}]


def test_a_uid_with_no_account_is_kept_by_its_number() -> None:
    """A socket owned by an unmapped uid is still owned by somebody."""
    text = _table(_connection_row("10.154.7.54", 41234, uid=424242))

    connections = caller_owners.parse_socket_table(
        text,
        router_addresses={ROUTER_ADDRESS},
        router_port=ROUTER_PORT,
        resolve_user=caller_owners._user_name,
    )

    assert connections[0]["user"] == "424242"


def test_an_unread_host_is_stated_with_its_reason(tmp_path: Path) -> None:
    """A host whose read fails names why, and its callers read unknown."""

    def failing_run(argv, **kwargs):
        assert kwargs["timeout"] == 3.0
        return subprocess.CompletedProcess(
            argv, 255, stdout="", stderr="ssh: connect to host x port 22: refused\n"
        )

    page = caller_owners.refresh(
        [REMOTE_HOST],
        router_host=ROUTER_ADDRESS,
        router_port=ROUTER_PORT,
        path=tmp_path / "map.json",
        now=NOW,
        timeout=3.0,
        run=failing_run,
    )

    (host,) = page["hosts"]
    assert host["state"] == "unread"
    assert "refused" in host["reason"]
    assert caller_owners.owner_for(page, "10.154.7.54", 41234) is None


def test_a_read_that_times_out_names_the_bound_and_leaves_nothing_running(
    tmp_path: Path,
) -> None:
    """The read is the reader's own child, bounded by the timeout it was given."""

    def timing_out(argv, **kwargs):
        assert kwargs["timeout"] == 2.5
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    page = caller_owners.refresh(
        [REMOTE_HOST],
        router_host=ROUTER_ADDRESS,
        router_port=ROUTER_PORT,
        path=tmp_path / "map.json",
        now=NOW,
        timeout=2.5,
        run=timing_out,
    )

    (host,) = page["hosts"]
    assert host["state"] == "unread"
    assert host["reason"] == "timed out after 2.5 s"


def test_a_local_host_is_read_without_ssh(monkeypatch) -> None:
    """A host that is this machine has its table read directly."""
    text = _table(_connection_row("10.154.7.54", 41234))
    monkeypatch.setattr(caller_owners, "is_local_host", lambda host: True)
    monkeypatch.setattr(caller_owners, "_local_text", lambda: (text, None))

    def unexpected_run(*args, **kwargs):
        raise AssertionError("a local host must not be read over ssh")

    report = caller_owners.read_host(
        "this-machine",
        router_addresses={ROUTER_ADDRESS},
        router_port=ROUTER_PORT,
        run=unexpected_run,
        resolve_user=_names,
    )

    assert report["state"] == "read"
    assert report["connections"] == [
        {"host": "10.154.7.54", "port": 41234, "user": "mcintos"}
    ]


def test_the_map_is_written_private_and_reads_measured(tmp_path: Path) -> None:
    map_path = tmp_path / "map.json"

    page = caller_owners.refresh(
        [REMOTE_HOST],
        router_host=ROUTER_ADDRESS,
        router_port=ROUTER_PORT,
        path=map_path,
        now=NOW,
        run=_reader(_connection_row(REMOTE_HOST, 41234)),
        resolve_user=_names,
    )

    assert page["state"] == "measured"
    assert map_path.stat().st_mode & 0o777 == 0o600
    read = caller_owners.read_map(map_path, now=NOW)
    assert caller_owners.owner_for(read, REMOTE_HOST, 41234) == "mcintos"


def test_a_map_older_than_its_lifetime_is_treated_as_absent(tmp_path: Path) -> None:
    map_path = tmp_path / "map.json"
    caller_owners.refresh(
        ["10.154.7.54"],
        router_host=ROUTER_ADDRESS,
        router_port=ROUTER_PORT,
        path=map_path,
        now=NOW,
        life_seconds=60.0,
        run=_reader(_connection_row("10.154.7.54", 41234)),
        resolve_user=_names,
    )

    later = caller_owners.read_map(map_path, now=NOW + timedelta(seconds=61))
    assert later["state"] == "stale"
    assert caller_owners.owner_for(later, "10.154.7.54", 41234) is None
    assert caller_owners.host_report(later)["state"] == "stale"


def test_an_absent_map_names_nobody(tmp_path: Path) -> None:
    page = caller_owners.read_map(tmp_path / "missing.json", now=NOW)
    assert page["state"] == "absent"
    assert caller_owners.owner_for(page, "10.154.9.9", 41234) is None


def test_a_lookup_never_crosses_hosts() -> None:
    page = {
        "state": "measured",
        "connections": [{"host": "10.0.0.1", "port": 41234, "user": "someone"}],
    }
    assert caller_owners.owner_for(page, "10.0.0.2", 41234) is None
    assert caller_owners.owner_for(page, "10.0.0.1", None) is None


def test_the_document_is_written_private_beside_the_map(tmp_path: Path) -> None:
    target = caller_owners.write_document(tmp_path / "callers.json", {"a": 1})
    assert target.read_text(encoding="utf-8") == json.dumps({"a": 1}, indent=2) + "\n"
    assert target.stat().st_mode & 0o777 == 0o600
    assert target.parent.stat().st_mode & 0o777 == 0o700


def test_configured_hosts_come_from_the_environment_in_order() -> None:
    assert caller_owners.configured_hosts(
        {"AMBIX_AGENT_CALLER_HOSTS": " b , a ,, "}
    ) == ("b", "a")
    assert caller_owners.configured_hosts({}) == ()


def test_the_router_origin_is_accepted_with_or_without_a_scheme() -> None:
    assert caller_owners.parse_origin("http://98dci4-gpu-0003:18802") == (
        "98dci4-gpu-0003",
        18802,
    )
    assert caller_owners.parse_origin("98dci4-gpu-0003:18802") == (
        "98dci4-gpu-0003",
        18802,
    )
    with pytest.raises(ValueError):
        caller_owners.parse_origin("98dci4-gpu-0003")


def test_the_hosts_to_read_are_the_ones_the_record_names() -> None:
    rows = [
        {"caller_hint": "10.154.7.54:40000|claude-cli/1"},
        {"caller_hint": "10.154.7.54:40001|curl/7"},
        {"caller_hint": "10.154.8.9:50000|codex/2"},
    ]
    assert caller_owners.client_hosts(rows) == ("10.154.7.54", "10.154.8.9")
    assert caller_owners.client_hosts(rows, limit=1) == ("10.154.7.54",)


def _reader(*rows: str):
    """A stand-in for :func:`subprocess.run` that answers with one table."""

    def run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, stdout=_table(*rows), stderr="")

    return run


def _record(directory: Path, *, host: str, port: int, stamp: datetime) -> Path:
    """One finished request naming the connection it came from."""
    row = {
        "timestamp": stamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "duration_s": 60.0,
        "gate_wait_s": 0.0,
        "caller_hint": f"{host}:{port}|curl/7.76.1",
        "status": "completed",
        "sample_fraction": 1.0,
    }
    path = directory / "requests.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def _published(directory: Path, *, now: datetime, run, hosts) -> dict:
    """Publish one callers document, the way the command does."""
    return lane_callers.publish_callers_document(
        directory,
        router_origin=f"{ROUTER_ADDRESS}:{ROUTER_PORT}",
        document_path=directory / "callers.json",
        map_path=directory / "map.json",
        hosts=hosts,
        now=now,
        run=run,
        resolve_user=_names,
    )


def test_a_later_publication_still_names_the_owner_of_the_same_connection(
    tmp_path: Path, monkeypatch
) -> None:
    """Two publications more than one lifetime apart both name the owner.

    The publication refreshes the map itself, so the second one reads the
    connection again instead of serving a page that expired in between. That is
    the whole point: freshness follows publishing rather than a separate
    command somebody has to remember.
    """
    monkeypatch.setattr(caller_owners, "is_local_host", lambda host: False)
    _record(tmp_path, host=REMOTE_HOST, port=41234, stamp=NOW - timedelta(seconds=60))
    reader = _reader(_connection_row(REMOTE_HOST, 41234))

    _published(tmp_path, now=NOW, run=reader, hosts=[REMOTE_HOST])
    first = json.loads((tmp_path / "callers.json").read_text(encoding="utf-8"))

    # Past the map's lifetime, and inside the callers window, so the second
    # publication's fresh page is the only thing that can name the owner.
    assert lane_callers.WINDOW_SECONDS > caller_owners.DEFAULT_LIFE_SECONDS
    later = NOW + timedelta(seconds=caller_owners.DEFAULT_LIFE_SECONDS + 20)
    _published(tmp_path, now=later, run=reader, hosts=[REMOTE_HOST])
    second = json.loads((tmp_path / "callers.json").read_text(encoding="utf-8"))

    (first_caller,) = first["callers"]["callers"]
    (second_caller,) = second["callers"]["callers"]
    assert first_caller["user"] == "mcintos"
    assert second_caller["user"] == "mcintos"
    assert caller_owners.owner_for(
        caller_owners.read_map(tmp_path / "map.json", now=later), REMOTE_HOST, 41234
    ) == "mcintos"


def test_a_published_document_lists_an_unread_host_with_its_reason(
    tmp_path: Path, monkeypatch
) -> None:
    """A host that cannot be read is stated, and its callers read unknown."""
    monkeypatch.setattr(caller_owners, "is_local_host", lambda host: False)
    _record(tmp_path, host=REMOTE_HOST, port=41234, stamp=NOW - timedelta(seconds=60))

    def failing_run(argv, **kwargs):
        return subprocess.CompletedProcess(
            argv, 255, stdout="", stderr="ssh: connect to host x port 22: refused\n"
        )

    _published(tmp_path, now=NOW, run=failing_run, hosts=[REMOTE_HOST])
    document = json.loads((tmp_path / "callers.json").read_text(encoding="utf-8"))

    (host,) = document["callers"]["owners"]["hosts"]
    assert host["host"] == REMOTE_HOST
    assert host["state"] == "unread"
    assert "refused" in host["reason"]
    (caller,) = document["callers"]["callers"]
    assert caller["user"] == "unknown"
