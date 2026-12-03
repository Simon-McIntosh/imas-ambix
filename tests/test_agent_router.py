from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from imas_ambix.agent import router
from imas_ambix.agent.request_receipts import read_receipt_rows
from imas_ambix.agent.router import RouterApp, Upstream
from tests.tool_input_markup_streams import (
    TOKEN,
    ToolUseEngine,
    chunk_text,
    engine_app,
    fixture_names,
    leaked_fixtures_gone,
    load_fixture,
    real_stream_bytes,
    sse_frames,
    split_at,
    tool_input_for,
)

SendMessage = dict[str, Any]


class Resolver:
    def __init__(self, upstreams: Sequence[Upstream]) -> None:
        self.upstreams = upstreams

    async def resolve(self) -> Sequence[Upstream]:
        return self.upstreams


def _card(model_id: str, *, context: int, count: int) -> dict[str, Any]:
    return {
        "id": model_id,
        "object": "model",
        "created": 123,
        "owned_by": "engine",
        "max_model_len": context,
        "ambix": {
            "accelerator_family": "H200 NVL",
            "accelerator_count": count,
            "checkpoint_precision": "FP8" if count == 8 else "INT4",
            "engine_extension": {"kept": True},
        },
    }


def _catalog_app(cards: Sequence[dict[str, Any]]) -> web.Application:
    app = web.Application()

    async def catalog(_: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": cards})

    app.router.add_get("/v1/models", catalog)
    return app


@asynccontextmanager
async def _server(app: web.Application):
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    sockets = site._server.sockets
    try:
        yield f"http://127.0.0.1:{sockets[0].getsockname()[1]}"
    finally:
        await runner.cleanup()


@asynccontextmanager
async def _router(upstreams: Sequence[Upstream], *, gate_file: Path | None = None):
    app = RouterApp(Resolver(upstreams), gate_file=gate_file)
    try:
        yield app
    finally:
        if app._session is not None:
            await app._session.close()


@asynccontextmanager
async def _router_with_receipts(
    upstreams: Sequence[Upstream], receipts_path: Path, **kwargs: Any
):
    app = RouterApp(
        Resolver(upstreams), request_receipts_path=receipts_path, **kwargs
    )
    try:
        yield app
    finally:
        if app._session is not None:
            await app._session.close()
        if app._receipts is not None:
            app._receipts.close()


def _read_rows(receipts_path: Path) -> list[dict[str, Any]]:
    return read_receipt_rows(receipts_path)


async def _invoke(
    app: RouterApp,
    method: str,
    path: str,
    body: bytes = b"",
    *,
    headers: list[tuple[bytes, bytes]] | None = None,
    on_send: Callable[[SendMessage, asyncio.Queue[SendMessage]], Awaitable[None]]
    | None = None,
) -> list[SendMessage]:
    incoming: asyncio.Queue[SendMessage] = asyncio.Queue()
    await incoming.put({"type": "http.request", "body": body})
    sent: list[SendMessage] = []

    async def receive() -> SendMessage:
        return await incoming.get()

    async def send(message: SendMessage) -> None:
        sent.append(message)
        if on_send is not None:
            await on_send(message, incoming)

    await app(
        {
            "type": "http",
            "method": method,
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": headers or [(b"content-type", b"application/json")],
        },
        receive,
        send,
    )
    return sent


def _body(messages: Sequence[SendMessage]) -> bytes:
    return b"".join(
        message.get("body", b"")
        for message in messages
        if message["type"] == "http.response.body"
    )


def _status(messages: Sequence[SendMessage]) -> int:
    return next(
        message["status"]
        for message in messages
        if message["type"] == "http.response.start"
    )


def test_union_catalog_preserves_native_cards_and_degrades(monkeypatch) -> None:
    async def exercise() -> None:
        first_card = _card("deepseek-v4-flash", context=131_072, count=2)
        second_card = _card("glm-5.3", context=202_752, count=4)
        validation_calls: list[object] = []
        validator = router.validate_catalog_metadata

        def record_validation(value: object):
            validation_calls.append(value)
            return validator(value)

        monkeypatch.setattr(router, "validate_catalog_metadata", record_validation)
        first = _catalog_app([first_card])
        second = _catalog_app([second_card])
        async with _server(first) as first_url, _server(second) as second_url:
            async with _router([Upstream(first_url), Upstream(second_url)]) as app:
                messages = await _invoke(app, "GET", "/v1/models")
                assert _status(messages) == 200
                cards = json.loads(_body(messages))["data"]
                assert cards == [first_card, second_card]
                assert validation_calls == [
                    {first_card["id"]: first_card["ambix"]},
                    {second_card["id"]: second_card["ambix"]},
                ]

            async with _router(
                [Upstream(first_url), Upstream("http://127.0.0.1:1")]
            ) as app:
                messages = await _invoke(app, "GET", "/v1/models")
                assert _status(messages) == 200
                assert json.loads(_body(messages))["data"] == [first_card]

    asyncio.run(exercise())


def test_duplicate_and_unknown_model_ids_are_refused() -> None:
    async def exercise() -> None:
        duplicate = _card("shared-native-id", context=32_768, count=4)
        engines = [_catalog_app([duplicate]), _catalog_app([duplicate])]
        async with (
            _server(engines[0]) as first_url,
            _server(engines[1]) as second_url,
            _router([Upstream(first_url), Upstream(second_url)]) as app,
        ):
            catalog = await _invoke(app, "GET", "/v1/models")
            assert _status(catalog) == 409
            assert b"duplicate model id: shared-native-id" in _body(catalog)
            request = json.dumps({"model": "shared-native-id"}).encode()
            inference = await _invoke(app, "POST", "/v1/messages", request)
            assert _status(inference) == 409

        only = _catalog_app([_card("known", context=4096, count=2)])
        async with (
            _server(only) as only_url,
            _router([Upstream(only_url)]) as app,
        ):
            request = json.dumps({"model": "not-known"}).encode()
            inference = await _invoke(app, "POST", "/v1/messages", request)
            assert _status(inference) == 404
            assert b"unknown model id: not-known" in _body(inference)

    asyncio.run(exercise())


def test_native_paths_route_with_auth_and_preserve_errors() -> None:
    async def exercise() -> None:
        seen: list[tuple[str, str, bytes]] = []

        async def catalog(_: web.Request) -> web.Response:
            return web.json_response(
                {"object": "list", "data": [_card("glm-5.3", context=8192, count=4)]}
            )

        async def endpoint(request: web.Request) -> web.Response:
            body = await request.read()
            seen.append((request.path, request.headers.get("Authorization", ""), body))
            if request.path == "/v1/chat/completions":
                return web.Response(
                    status=429,
                    body=b'{"upstream":"limited"}',
                    headers={
                        "x-engine-error": "preserved",
                        "content-type": "application/json",
                    },
                )
            return web.Response(
                body=b'{"native":true}', content_type="application/json"
            )

        engine = web.Application()
        engine.router.add_get("/v1/models", catalog)
        engine.router.add_post("/{tail:.*}", endpoint)
        async with _server(engine) as engine_url:
            upstream = Upstream(engine_url, ("Authorization", "Bearer engine-key"))
            async with _router([upstream]) as app:
                for path in ("/v1/messages", "/v1/messages/count_tokens"):
                    request = json.dumps({"model": "glm-5.3", "path": path}).encode()
                    response = await _invoke(app, "POST", path, request)
                    assert _status(response) == 200
                    assert _body(response) == b'{"native":true}'

                request = json.dumps({"model": "glm-5.3"}).encode()
                response = await _invoke(app, "POST", "/v1/chat/completions", request)
                assert _status(response) == 429
                assert _body(response) == b'{"upstream":"limited"}'
                start = next(
                    item for item in response if item["type"] == "http.response.start"
                )
                assert (b"x-engine-error", b"preserved") in start["headers"]

        assert [item[0] for item in seen] == [
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/chat/completions",
        ]
        assert all(item[1] == "Bearer engine-key" for item in seen)

    asyncio.run(exercise())


def test_requested_output_is_capped_to_a_quarter_of_the_model_window() -> None:
    async def exercise() -> None:
        seen: list[bytes] = []

        async def catalog(_: web.Request) -> web.Response:
            return web.json_response(
                {"object": "list", "data": [_card("glm-5.3", context=98_304, count=4)]}
            )

        async def endpoint(request: web.Request) -> web.Response:
            seen.append(await request.read())
            return web.Response(
                body=b'{"native":true}', content_type="application/json"
            )

        engine = web.Application()
        engine.router.add_get("/v1/models", catalog)
        engine.router.add_post("/{tail:.*}", endpoint)
        async with (
            _server(engine) as engine_url,
            _router([Upstream(engine_url)]) as app,
        ):
            messages = json.dumps(
                {"model": "glm-5.3", "messages": [], "max_tokens": 32_000}
            ).encode()
            response = await _invoke(app, "POST", "/v1/messages", messages)
            assert _status(response) == 200

            chat = json.dumps(
                {
                    "model": "glm-5.3",
                    "messages": [],
                    "max_completion_tokens": 98_304,
                }
            ).encode()
            response = await _invoke(app, "POST", "/v1/chat/completions", chat)
            assert _status(response) == 200

            within = json.dumps(
                {"model": "glm-5.3", "messages": [], "max_tokens": 4_096}
            ).encode()
            response = await _invoke(app, "POST", "/v1/messages", within)
            assert _status(response) == 200

            plain = b'{"model": "glm-5.3", "messages": []}'
            response = await _invoke(app, "POST", "/v1/messages", plain)
            assert _status(response) == 200

        assert json.loads(seen[0])["max_tokens"] == 24_576
        assert json.loads(seen[1])["max_completion_tokens"] == 24_576
        assert json.loads(seen[2])["max_tokens"] == 4_096
        assert seen[3] == plain

    asyncio.run(exercise())


def test_sse_bytes_are_identical_and_disconnect_closes_upstream(
    tmp_path, monkeypatch
) -> None:
    async def exercise() -> None:
        first_event = (
            b"event: content_block_start\n"
            b'data: {"type":"thinking","signature":"sig-raw"}\n\n'
        )
        second_event = (
            b"event: content_block_delta\n"
            b'data: {"type":"tool_use","id":"toolu_exact"}\n\n'
        )
        upstream_response_closed = asyncio.Event()
        stream_calls = 0
        original_close = router.aiohttp.ClientResponse.close

        def observe_router_close(response) -> None:
            if response.request_info.url.path == "/v1/messages":
                upstream_response_closed.set()
            original_close(response)

        monkeypatch.setattr(
            router.aiohttp.ClientResponse, "close", observe_router_close
        )

        async def catalog(_: web.Request) -> web.Response:
            return web.json_response(
                {"object": "list", "data": [_card("streamer", context=4096, count=2)]}
            )

        async def stream(request: web.Request) -> web.StreamResponse:
            nonlocal stream_calls
            stream_calls += 1
            response = web.StreamResponse(headers={"content-type": "text/event-stream"})
            await response.prepare(request)
            await response.write(first_event)
            if stream_calls == 1:
                await asyncio.sleep(0.02)
                await response.write(second_event)
                await response.write_eof()
            else:
                with suppress(TimeoutError):
                    await asyncio.wait_for(
                        upstream_response_closed.wait(), timeout=0.25
                    )
            return response

        engine = web.Application()
        engine.router.add_get("/v1/models", catalog)
        engine.router.add_post("/v1/messages", stream)
        async with _server(engine) as engine_url:
            request = json.dumps({"model": "streamer", "stream": True}).encode()
            async with _router([Upstream(engine_url)]) as app:
                response = await _invoke(app, "POST", "/v1/messages", request)
                assert _status(response) == 200
                assert _body(response) == first_event + second_event
            upstream_response_closed.clear()

            disconnected = False

            async def disconnect_after_first(
                message: SendMessage, incoming: asyncio.Queue[SendMessage]
            ) -> None:
                nonlocal disconnected
                if (
                    message["type"] == "http.response.body"
                    and message.get("body")
                    and not disconnected
                ):
                    disconnected = True
                    await incoming.put({"type": "http.disconnect"})

            gate_file = tmp_path / "router-gate.json"
            gate_file.write_text(
                json.dumps({"width": 1, "wait_seconds": 1.0}), encoding="utf-8"
            )
            async with _router([Upstream(engine_url)], gate_file=gate_file) as app:
                await _invoke(
                    app,
                    "POST",
                    "/v1/messages",
                    request,
                    on_send=disconnect_after_first,
                )
                assert upstream_response_closed.is_set()
                assert app._generation_gate.in_flight == 0
                assert app._generation_gate.waiting == 0

    asyncio.run(exercise())


def test_router_advertises_holds_on_catalog_errors_and_relay():
    async def exercise():
        engine = _catalog_app([_card("sample", context=4096, count=4)])

        async def completion(_request):
            return web.json_response(
                {"choices": [{"message": {"content": "answer"}}]},
                headers={
                    "x-ambix-upstream": "forged",
                    "x-ambix-router-features": "forged",
                },
            )

        engine.router.add_post("/v1/chat/completions", completion)
        async with _server(engine) as origin, _router([Upstream(origin)]) as app:
            requests = [
                ("GET", "/v1/models", b""),
                ("GET", "/missing", b""),
                ("POST", "/v1/chat/completions", b"invalid"),
                ("POST", "/v1/chat/completions", b'{"model":"missing"}'),
                ("POST", "/v1/chat/completions", b'{"model":"sample"}'),
            ]
            for method, path, body in requests:
                messages = await _invoke(app, method, path, body)
                start = next(m for m in messages if m["type"] == "http.response.start")
                headers = {name.lower(): value for name, value in start["headers"]}
                assert headers[b"x-ambix-router-features"] == b"held-registrations"
                if body == b'{"model":"sample"}':
                    assert headers[b"x-ambix-upstream"] == origin.encode()
                    assert _status(messages) == 200
                else:
                    assert b"x-ambix-upstream" not in headers

    asyncio.run(exercise())


def _stream_body(
    label: str, messages: list[dict[str, Any]], **extra: Any
) -> bytes:
    payload: dict[str, Any] = {
        "model": "streamer",
        "stream": True,
        "label": label,
        "messages": messages,
    }
    payload.update(extra)
    return json.dumps(payload).encode()


def _markup_log(tmp_path: Path) -> list[SendMessage]:
    path = tmp_path / "tool-input-markup.jsonl"
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _relays(tmp_path: Path, engine: ToolUseEngine):
    """Run one request through a receipts-backed router and return what it sent."""

    @asynccontextmanager
    async def run():
        receipts = tmp_path / "requests.jsonl"
        async with (
            _server(engine_app(engine)) as upstream,
            _router_with_receipts(
                [Upstream(upstream)],
                receipts,
                receipt_max_rows_per_s=float("inf"),
            ) as app,
        ):
            yield app, receipts

    return run()


@pytest.mark.skipif(leaked_fixtures_gone(), reason="origin fixtures are not present")
@pytest.mark.parametrize("name", fixture_names("clean") or [""])
def test_a_clean_tool_input_relays_byte_identical(tmp_path: Path, name: str) -> None:
    """A response with no structural opening passes through unmodified."""

    async def exercise() -> None:
        engine = ToolUseEngine()
        argument = tool_input_for(name)
        frames = sse_frames(argument, chunk_text(name))
        engine.add("clean", frames)
        async with _relays(tmp_path, engine) as (app, receipts):
            sent = await _invoke(
                app,
                "POST",
                "/v1/messages",
                _stream_body("clean", [{"role": "user", "content": "read it"}]),
            )

        assert _body(sent) == frames
        assert [row["status"] for row in _read_rows(receipts)] == ["completed"]
        assert [line["kind"] for line in _markup_log(tmp_path)] == []

    asyncio.run(exercise())


def test_a_real_serve_stream_with_special_characters_relays_byte_identical(
    tmp_path: Path,
) -> None:
    """The guard reads the serve's own encoding, which is raw UTF-8.

    The captured stream carries a literal ``<``, ``≥`` and ``Ω`` in its tool
    input and no ``\\u003c`` escape, so this pins the encoding the synthetic
    streams are built in and proves a stream with no opening is untouched.
    """
    frames = real_stream_bytes()
    assert b"\\u003c" not in frames
    assert b"<" in frames and "≥".encode() in frames and "Ω".encode() in frames

    async def exercise() -> None:
        engine = ToolUseEngine()
        engine.add("real", frames)
        async with _relays(tmp_path, engine) as (app, receipts):
            sent = await _invoke(
                app,
                "POST",
                "/v1/messages",
                _stream_body("real", [{"role": "user", "content": "read it"}]),
            )

        assert _body(sent) == frames
        assert [row["status"] for row in _read_rows(receipts)] == ["completed"]
        assert [line["kind"] for line in _markup_log(tmp_path)] == []

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "quoted",
    (
        '{"note": "' + TOKEN + '"}',
        '{"note": "' + TOKEN + ' >"}',
        '{"note": "' + TOKEN + '/ calls"}',
    ),
)
def test_a_bare_token_without_a_tag_name_relays_byte_identical(
    tmp_path: Path, quoted: str
) -> None:
    """Quoting the token alone is legitimate and must not be stopped.

    This is the guard's negative control for its own matcher: a response that
    mentions the format is exactly what the census, the plan and a test write.
    """

    async def exercise() -> None:
        engine = ToolUseEngine()
        frames = sse_frames(quoted, split_at(quoted, range(1, len(quoted))))
        engine.add("bare", frames)
        async with _relays(tmp_path, engine) as (app, receipts):
            sent = await _invoke(
                app,
                "POST",
                "/v1/messages",
                _stream_body("bare", [{"role": "user", "content": "quote it"}]),
            )

        assert _body(sent) == frames
        assert [row["status"] for row in _read_rows(receipts)] == ["completed"]
        assert [line["kind"] for line in _markup_log(tmp_path)] == []

    asyncio.run(exercise())


def test_a_stopped_turn_is_passed_through_on_retry_and_stopped_again_for_new_messages(
    tmp_path: Path,
) -> None:
    """A turn that must quote the markup costs one retry, never a livelock.

    The first request is stopped. The second carries the same ``messages`` and
    differs only in a field outside ``messages``, so it is the same turn: its
    response is forwarded byte-identical and logged as a pass-through. A third
    request whose ``messages`` differ is a different turn and is stopped again.
    """

    async def exercise() -> None:
        engine = ToolUseEngine()
        quoted = '{"command": "echo hi", "description": "see ' + TOKEN + ' calls>"}'
        frames = sse_frames(quoted, split_at(quoted, range(1, len(quoted))))
        engine.add("turn", frames)
        same = [{"role": "user", "content": "do it"}]
        other = [{"role": "user", "content": "do it differently"}]
        async with _relays(tmp_path, engine) as (app, receipts):
            first = await _invoke(
                app, "POST", "/v1/messages", _stream_body("turn", same)
            )
            second = await _invoke(
                app,
                "POST",
                "/v1/messages",
                _stream_body("turn", same, max_tokens=7),
            )
            third = await _invoke(
                app, "POST", "/v1/messages", _stream_body("turn", other)
            )

        assert b'"message_stop"' not in _body(first)
        assert _body(second) == frames
        assert b'"message_stop"' not in _body(third)
        kinds = [line["kind"] for line in _markup_log(tmp_path)]
        assert kinds.count("firing") == 2
        assert "pass-through" in kinds
        assert "recognised-retry" in kinds
        statuses = [row["status"] for row in _read_rows(receipts)]
        assert statuses == ["aborted", "completed", "aborted"]

    asyncio.run(exercise())
