"""Recognise a model's tool-call markup inside a streamed tool argument.

The local lane's DeepSeek-V4.1-Flash model sometimes writes its own DSML
tool-call markup into a tool argument instead of making a second call. The
serve's parser delivers that text faithfully, so the router's relay is the one
layer every local-lane response passes through, and this module is where the
relay recognises a structural opening and stops the response before the client
completes the call.

A structural opening is the DSML token followed by a tag name -- ``calls``,
``invoke`` or ``parameter``. The bare token alone is not an opening: a document
or a test that quotes the format writes the token without a tag, and those
responses must pass untouched.

Matching runs over the accumulated tool input with JSON string escapes decoded,
because a serve may write the opening as ``\\u003c`` or ``\\uff5c`` rather than
as the DSML characters themselves. A serve that writes the characters literally,
as the local lane does, decodes to the same text.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping
from typing import Any

# The DSML block token: ``<`` + U+FF5C + ``DSML`` + U+FF5C.
TOKEN = "<｜DSML｜"

# A structural opening is the token, optional whitespace, then one of the three
# DSML tag names. The trailing boundary keeps ``callsomething`` from matching.
STRUCTURAL_OPENING = re.compile(
    re.escape(TOKEN) + r"\s*(?:calls|invoke|parameter)\b"
)

_JSON_ESCAPE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])')
_JSON_ESCAPE_VALUE = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}

# The tail of the accumulated input re-scanned on each delta. A match is short,
# so a window that carries the new delta plus enough preceding text to close a
# match, an escape and a whitespace run cannot miss one, and the scan stays
# linear in the stream rather than quadratic in the tool input.
_SCAN_WINDOW = 128

RETENTION_S = 3600.0


def decode_json_string_escapes(text: str) -> str:
    """Decode the JSON string escapes in *text*, leaving anything else alone.

    A serve that emits the opening as ``\\u003c`` or ``\\uff5c`` writes the
    escape into the tool-input text, so the characters the model meant only
    appear once the escape is decoded. Text that already carries the literal
    characters is unchanged.
    """

    def replace(match: re.Match[str]) -> str:
        sequence = match.group(1)
        if sequence[0] == "u":
            return chr(int(sequence[1:], 16))
        return _JSON_ESCAPE_VALUE[sequence]

    return _JSON_ESCAPE.sub(replace, text)


def find_structural_opening(text: str) -> str | None:
    """Return the structural DSML opening in *text*, or None when it has none."""
    match = STRUCTURAL_OPENING.search(decode_json_string_escapes(text))
    return match.group(0) if match is not None else None


class ToolInputWatch:
    """Accumulate streamed tool input and report a structural opening in it.

    Fed every event record a response decodes, it joins each ``input_json_delta``
    fragment into its content block's input, so an opening split across several
    deltas -- including one split inside the token itself -- is recognised once
    the last fragment arrives. The reported opening is cleared by
    :meth:`consume_opening`, so a relay decides once per response.
    """

    def __init__(self) -> None:
        self._partial: dict[int, str] = {}
        self._opening: str | None = None

    @property
    def matched_opening(self) -> str | None:
        return self._opening

    def consume_opening(self) -> str | None:
        opening = self._opening
        self._opening = None
        return opening

    def observe(self, record: Mapping[str, Any]) -> None:
        """Read one decoded SSE event record."""
        if record.get("type") != "content_block_delta":
            return
        delta = record.get("delta")
        if not isinstance(delta, Mapping):
            return
        if delta.get("type") != "input_json_delta":
            return
        partial = delta.get("partial_json")
        index = record.get("index")
        if not isinstance(partial, str) or not isinstance(index, int):
            return
        accumulated = self._partial.get(index, "") + partial
        self._partial[index] = accumulated
        if self._opening is not None:
            return
        self._opening = find_structural_opening(
            accumulated[-(len(partial) + _SCAN_WINDOW) :]
        )


class ToolInputMarkupGuard:
    """Remember the turns the relay stopped so a retry is never a livelock.

    A random leak almost never recurs when a turn is sampled again, but a turn
    that deliberately quotes the markup will carry the opening on every retry.
    The guard therefore stops a given turn at most once: a key it has stopped is
    forwarded untouched for the retention window, and the first later request
    carrying that key is reported as a recognised retry.
    """

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        retention_s: float = RETENTION_S,
    ) -> None:
        self._clock = clock
        self._retention_s = retention_s
        self._stopped: dict[str, float] = {}
        self._retry_logged: set[str] = set()

    def _prune(self) -> None:
        cutoff = self._clock() - self._retention_s
        for key, stopped_at in list(self._stopped.items()):
            if stopped_at < cutoff:
                del self._stopped[key]
                self._retry_logged.discard(key)

    def note_request(self, turn_key: str) -> bool:
        """True when this is the first later request carrying a stopped key."""
        self._prune()
        if turn_key in self._stopped and turn_key not in self._retry_logged:
            self._retry_logged.add(turn_key)
            return True
        return False

    def classify(self, turn_key: str) -> str:
        """``pass-through`` for a stopped key, ``firing`` for a new one."""
        self._prune()
        return "pass-through" if turn_key in self._stopped else "firing"

    def record_stop(self, turn_key: str) -> None:
        self._prune()
        self._stopped[turn_key] = self._clock()


def markup_event(
    *,
    kind: str,
    turn_key: str,
    body_digest: str,
    caller_hint: str,
    opening: str | None,
    now: str,
) -> dict[str, Any]:
    """The JSON line one firing, pass-through or recognised retry is logged as."""
    return {
        "timestamp": now,
        "kind": kind,
        "turn_key": turn_key,
        "body_digest": body_digest,
        "caller_hint": caller_hint,
        "opening": opening,
    }


def messages_turn_key(payload: Any) -> str:
    """Digest the request's ``messages`` array in canonical JSON.

    The guard keys a turn on the conversation, not on the whole body: a retried
    turn resends the same messages, but nothing establishes that the client
    resends every other byte, so a whole-body key would miss its own retry.
    """
    messages = payload.get("messages") if isinstance(payload, Mapping) else None
    canonical = json.dumps(
        messages, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
