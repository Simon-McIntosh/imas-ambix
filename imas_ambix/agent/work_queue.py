"""The work lined up for the local lane, read from the dispatcher's own record.

The router's gate counts model requests: a request is in a slot while it
generates and waits at the gate for seconds when every slot is taken. That
says nothing about how much work is lined up, because a worker that has not
been launched sends no request. The dispatcher keeps one small JSON pointer
per request it has accepted, from the moment it is queued until its run is
recorded, and this module counts those pointers:

``workers``
    Runs launched on the local lane and still going. A worker holds a gate
    slot only while it generates; between turns it runs tools and holds none,
    so there are normally more workers than requests in use.
``ready``
    Requests with nothing left to wait for but a free worker slot.
``held_by_admission``
    Queued requests the last admission pass recorded a hold on, with
    ``admission_reason`` naming the commonest reason. A hold for a plan
    review, a retry back-off, a claim or a refusal is not a lane seat, so
    counting one of these as ready would report work the gate will not launch.
    ``held_projects`` counts the same requests by the project each one belongs
    to, so the panel can name whose work a hold describes.
``unread``
    Queued requests carrying no admission verdict at all: the pass has not
    judged them yet, or its record cannot be read. They are counted here
    rather than as ready, because nothing has said they would launch.
    ``unread_projects`` counts them by project for the same reason.
``waiting``
    Requests whose plan section waits on another section that has not landed.
``paused``
    Requests set aside: held by a decision, or backing off after a failed
    launch.
``oldest_ready_seconds``
    How long the longest-waiting ready request has been queued.

The verdict is the one the admission pass writes on the pointer itself, under
``last_admission`` for every request it did not launch and under ``pass_hold``
for one it held, the latter naming the reason in words. Both are read here
because the pass writes each on a different path and a pointer can carry
either; a request the pass has considered carries at least one.

A pointer is parsed again only when its file has changed, so a refresh costs
one ``stat`` per pointer and a parse of the few that moved.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any

__all__ = ["default_directory", "read"]

RUNNING = {"working", "starting"}

#: What a request with no project recorded is counted under, matching the
#: label the request record uses for traffic it could not attribute.
UNATTRIBUTED = "unattributed"

#: The phases in which a queued request waits on something other than a seat.
NOT_ADMISSIBLE_PHASES = frozenset({"awaiting-upstream", "blocked-upstream"})

#: The admission verdicts that leave a free lane seat as the request's whole
#: wait. ``held-for-allowance`` is the session's share of the worker slots,
#: ``held-by-gate`` a full router gate, and ``stalled`` a request a pass found
#: admissible with room on the lane and did not launch. Every other verdict
#: names something the lane cannot clear -- a plan review, a retry back-off, a
#: claim, a refusal, a dead login -- so a request under one would not launch
#: when a slot frees and is not ready.
SEAT_VERDICTS = frozenset({"held-for-allowance", "held-by-gate", "stalled"})

# path -> ((mtime_ns, size), the fields of the pointer this module reads)
_SEEN: dict[str, tuple[tuple[int, int], dict[str, Any] | None]] = {}


def default_directory() -> Path:
    """Where the dispatcher keeps its pointers for requests still in flight."""
    home = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(home) / "reckon" / "crew" / "live"


def _pointer(path: Path) -> dict[str, Any] | None:
    """The fields read from one pointer, or None when it cannot be read."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    local = payload.get("local")
    if local is None:
        # A run that is still starting has no lane flag yet, only a backend.
        local = str(payload.get("backend") or "").endswith("local")
    return {
        "phase": payload.get("phase"),
        "local": bool(local),
        "project": str(payload.get("project") or UNATTRIBUTED),
        "queued_at": payload.get("queued_at"),
        "set_aside": bool(payload.get("queue_hold")),
        "verdict": _verdict(payload),
    }


def _verdict(payload: dict[str, Any]) -> dict[str, Any] | None:
    """The last admission verdict recorded for one request, or None.

    The pass writes ``last_admission`` for every queued request it did not
    launch, and ``pass_hold`` on one it held with the reason in words; a
    request the pass considered can carry either, and the later stamp is the
    one that stands. A request carrying neither has not been judged, which is
    a different fact from a judged request whose verdict names a wait, and the
    caller counts it as unread rather than as ready.
    """
    recorded: list[tuple[str, dict[str, Any]]] = []
    for key in ("last_admission", "pass_hold"):
        record = payload.get(key)
        if not isinstance(record, dict):
            continue
        name = record.get("verdict")
        if not isinstance(name, str) or not name:
            continue
        reason = record.get("reason")
        recorded.append(
            (
                str(record.get("recorded_at") or ""),
                {
                    "verdict": name,
                    "reason": reason if isinstance(reason, str) and reason else None,
                },
            )
        )
    if not recorded:
        return None
    return max(recorded, key=lambda item: item[0])[1]


def _age(stamp: object, now: _dt.datetime) -> float | None:
    if not isinstance(stamp, str):
        return None
    try:
        then = _dt.datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    if then.tzinfo is None:
        then = then.replace(tzinfo=_dt.UTC)
    return max(0.0, (now - then).total_seconds())


def read(
    directory: str | Path | None = None, now: _dt.datetime | None = None
) -> dict[str, Any] | None:
    """The local lane's work, counted; None when there is no record to read."""
    root = Path(directory) if directory is not None else default_directory()
    try:
        entries = [entry for entry in os.scandir(root) if entry.name.endswith(".json")]
    except OSError:
        return None
    now = now or _dt.datetime.now(_dt.UTC)
    counts = {
        "workers": 0,
        "ready": 0,
        "held_by_admission": 0,
        "unread": 0,
        "waiting": 0,
        "paused": 0,
    }
    oldest: float | None = None
    # project -> how many held requests belong to it, and how many unjudged
    held_projects: dict[str, int] = {}
    unread_projects: dict[str, int] = {}
    # reason -> [how many requests it holds, the age of the oldest of them]
    held_reasons: dict[str, list[Any]] = {}
    present = set()
    for entry in entries:
        try:
            stat = entry.stat()
        except OSError:
            continue
        present.add(entry.path)
        key = (stat.st_mtime_ns, stat.st_size)
        seen = _SEEN.get(entry.path)
        if seen is None or seen[0] != key:
            seen = (key, _pointer(Path(entry.path)))
            _SEEN[entry.path] = seen
        pointer = seen[1]
        if not pointer or not pointer["local"]:
            continue
        phase = pointer["phase"]
        if phase in RUNNING:
            counts["workers"] += 1
        elif phase == "held" or (phase == "queued" and pointer["set_aside"]):
            counts["paused"] += 1
        elif phase in NOT_ADMISSIBLE_PHASES:
            counts["waiting"] += 1
        elif phase == "queued":
            age = _age(pointer["queued_at"], now)
            verdict = pointer["verdict"]
            if verdict is not None and verdict["verdict"] in SEAT_VERDICTS:
                counts["ready"] += 1
                if age is not None and (oldest is None or age > oldest):
                    oldest = age
                continue
            if verdict is None:
                counts["unread"] += 1
                unread_projects[pointer["project"]] = (
                    unread_projects.get(pointer["project"], 0) + 1
                )
                continue
            counts["held_by_admission"] += 1
            held_projects[pointer["project"]] = (
                held_projects.get(pointer["project"], 0) + 1
            )
            reason = str(verdict["reason"] or verdict["verdict"])
            tally = held_reasons.setdefault(reason, [0, None])
            tally[0] += 1
            if age is not None and (tally[1] is None or age > tally[1]):
                tally[1] = age
    for path in [
        path for path in _SEEN if path.startswith(str(root)) and path not in present
    ]:
        del _SEEN[path]
    reason = None
    if held_reasons:
        reason = max(
            held_reasons,
            key=lambda name: (
                held_reasons[name][0],
                held_reasons[name][1] if held_reasons[name][1] is not None else -1.0,
            ),
        )
    return {
        **counts,
        "held_projects": held_projects,
        "unread_projects": unread_projects,
        "admission_reason": reason,
        "oldest_ready_seconds": oldest,
    }
