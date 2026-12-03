"""Stub serve streams that carry a tool input through the router.

The relay tests drive ``RouterApp._relay`` against a fake aupstream that streams a
tool-call response exactly as the serve does: the tool input split into
``input_json_delta`` events, at the cuts the serve's own tokenizer makes and at
every cut inside the DSML opening token.

The leaked and clean tool inputs come from the origin investigation's fixtures.
Those fixtures are operator state under the crew reports directory rather than
test data in the tree, so the path is resolved from the environment (and the
tests skip if it is absent, never pass).
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from aiohttp import web

REPORTS_DIR = Path(
    os.environ.get(
        "ATCCNMM_REPORTS",
        os.path.expanduser(
            "~/.config/reckon/crew/reports/imas-ambix/"
            "a-tool-call-carries-no-model-markup"
        ),
    )
)
FIXTURES_DIR = REPORTS_DIR / "fixtures"
TOKEN = "<｜DSML｜"
REAL_STREAM = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "tool_input_markup"
    / "real-stream-special-chars.sse"
)


def real_stream_bytes() -> bytes:
    """One stream captured from the serve through the router.

    Its tool input carries a literal ``<``, ``≥`` and ``Ω``, so it records how
    the serve encodes a tool input: raw UTF-8 inside ``partial_json``, never a
    ``\\u003c`` escape.
    """
    return REAL_STREAM.read_bytes()


def fixture_index() -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / "index.json").read_text(encoding="utf-8"))


def load_fixture(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def leaked_fixtures_gone() -> bool:
    return not (FIXTURES_DIR / "index.json").is_file()


def fixture_names(group: str) -> list[str]:
    try:
        return [
            entry["file"]
            for entry in fixture_index()["fixtures"]
            if entry["group"] == group
        ]
    except OSError, ValueError:
        return []


def leaked_fixture_names() -> list[str]:
    return [
        entry["file"]
        for entry in fixture_index()["fixtures"]
        if entry["group"] == "leak"
    ]


def clean_fixture_names() -> list[str]:
    return [
        entry["file"]
        for entry in fixture_index()["fixtures"]
        if entry["group"] == "clean"
    ]


def tool_input_for(name: str) -> str:
    """The argument the serve delivers for a fixture's tool call.

    A leaked fixture records the delivered argument directly. A clean fixture
    records only the completion it was parsed from, so its tool input is that
    completion's parsed argument.
    """
    fixture = load_fixture(name)
    delivered = fixture["delivered_argument"]
    if delivered is not None:
        return delivered
    calls = fixture["candidates"]["whole"]["detect_parse"]["calls"]
    return calls[0]["parameters"]


def cuts_for(name: str) -> list[int]:
    """The serve's own cuts plus every cut inside the opening token.

    A fixture's index entry records the tokenizer-boundary cuts at which its
    candidate completion reproduces the delivered argument, and the offsets
    inside the opening token; both are where the serve may split the input, so
    a stream must survive a split at any of them.
    """
    entry = next(item for item in fixture_index()["fixtures"] if item["file"] == name)
    fixture = load_fixture(name)
    cuts: set[int] = set()
    reproduces = entry.get("reproduces") or {}
    for shape in ("b", "c", "a"):
        detail = reproduces.get(shape) or {}
        for key in ("tokenizer_boundary_cuts", "inside_cuts"):
            for cut in detail.get(key) or ():
                if isinstance(cut, int):
                    cuts.add(cut)
    token_pos = fixture.get("token_pos")
    if isinstance(token_pos, int):
        cuts.update(token_pos + offset for offset in range(len(TOKEN) + 1))
    text = tool_input_for(name)
    cuts.add(0)
    cuts.add(len(text))
    return sorted(cut for cut in cuts if 0 <= cut <= len(text))


def chunk_text(name: str, text: str | None = None) -> list[str]:
    if text is None:
        text = tool_input_for(name)
        cuts: Iterable[int] = cuts_for(name)
    else:
        cuts = range(1, len(text))
    return split_at(text, cuts)


def split_at(text: str, cuts: Iterable[int]) -> list[str]:
    boundaries = sorted({0, len(text), *cuts})
    return [
        text[start:end]
        for start, end in zip(boundaries, boundaries[1:], strict=False)
        if end > start
    ]


def sse_frames(text: str, chunks: Iterable[str], *, escaped: bool = False) -> bytes:
    """One streamed Anthropic tool_use response as the serve writes it."""
    frames: list[bytes] = []

    def event(name: str, payload: dict[str, Any]) -> None:
        frames.append(
            b"event: "
            + name.encode()
            + b"\ndata: "
            + json.dumps(payload, ensure_ascii=False).encode()
            + b"\n\n"
        )

    event(
        "message_start",
        {"type": "message_start", "message": {"id": "m", "role": "assistant"}},
    )
    event(
        "content_block_start",
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {
                "type": "tool_use",
                "id": "toolu",
                "name": "Bash",
                "input": {},
            },
        },
    )
    for chunk in chunks:
        if escaped:
            chunk = chunk.replace("<", "\\u003c").replace(TOKEN[1], "\\uff5c")
        event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": chunk},
            },
        )
    event("content_block_stop", {"type": "content_block_stop", "index": 1})
    event(
        "message_delta",
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
    )
    event("message_stop", {"type": "message_stop"})
    return b"".join(frames)


class ToolUseEngine:
    """A stub serve streaming one tool-call response per labelled request."""

    def __init__(self) -> None:
        self.streams: dict[str, bytes] = {}

    def add(self, label: str, frames: bytes) -> None:
        self.streams[label] = frames

    async def completion(self, request: web.Request) -> web.StreamResponse:
        payload = await request.json()
        label = str(payload.get("label", "request"))
        frames = self.streams[label]
        response = web.StreamResponse(headers={"content-type": "text/event-stream"})
        await response.prepare(request)
        for offset in range(0, len(frames), 96):
            await response.write(frames[offset : offset + 96])
            await asyncio.sleep(0)
        await response.write_eof()
        await asyncio.sleep(0)
        return response


def engine_app(engine: ToolUseEngine) -> web.Application:
    app = web.Application()

    async def catalog(_: web.Request) -> web.Response:
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "id": "streamer",
                        "object": "model",
                        "created": 123,
                        "owned_by": "engine",
                        "max_model_len": 4096,
                    }
                ],
            }
        )

    app.router.add_get("/v1/models", catalog)
    app.router.add_post("/v1/messages", engine.completion)
    app.router.add_post("/v1/chat/completions", engine.completion)
    return app
