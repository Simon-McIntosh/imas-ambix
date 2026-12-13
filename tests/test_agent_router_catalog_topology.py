"""The router's catalog states each release's topology from the registration.

An engine that cannot echo site metadata (SGLang takes no middleware) serves a
card with no ``ambix`` block. The router annotates that card from the serve's
own registration, so a consumer learns the topology from the router it already
talks to and needs no file under the operator's home.
"""

from __future__ import annotations

import asyncio
import json

from imas_ambix.agent.router import Upstream
from tests.test_agent_router import (
    _body,
    _catalog_app,
    _invoke,
    _router,
    _server,
    _status,
)


def _bare_card(model_id: str) -> dict[str, object]:
    return {
        "id": model_id,
        "object": "model",
        "created": 123,
        "owned_by": "sglang",
        "max_model_len": 262_144,
    }


def _served_cards(upstream_kwargs: dict[str, object], card: dict[str, object]):
    async def exercise() -> list[dict[str, object]]:
        async with _server(_catalog_app([card])) as url:
            upstream = Upstream(url, **upstream_kwargs)
            async with _router([upstream]) as app:
                messages = await _invoke(app, "GET", "/v1/models")
                assert _status(messages) == 200
                return json.loads(_body(messages))["data"]

    return asyncio.run(exercise())


def test_a_registered_engine_without_metadata_is_annotated() -> None:
    cards = _served_cards(
        {
            "model_id": "deepseek-v4.1-flash",
            "accelerator_count": 4,
            "accelerator_family": "H200",
            "checkpoint_precision": "mxfp4+fp8",
        },
        _bare_card("deepseek-v4.1-flash"),
    )
    assert cards == [
        {
            **_bare_card("deepseek-v4.1-flash"),
            "ambix": {
                "accelerator_family": "H200",
                "accelerator_count": 4,
                "checkpoint_precision": "mxfp4+fp8",
            },
        }
    ]


def test_an_engine_that_states_its_own_metadata_is_served_unchanged() -> None:
    own = {
        **_bare_card("glm-5.3"),
        "ambix": {
            "accelerator_family": "H200",
            "accelerator_count": 8,
            "checkpoint_precision": "fp8",
        },
    }
    cards = _served_cards(
        {
            "accelerator_count": 4,
            "accelerator_family": "H200",
            "checkpoint_precision": "int4",
        },
        own,
    )
    assert cards == [own]


def test_an_unregistered_engine_is_served_without_an_invented_topology() -> None:
    """The control: no registration, no annotation."""
    cards = _served_cards({}, _bare_card("deepseek-v4.1-flash"))
    assert cards == [_bare_card("deepseek-v4.1-flash")]


def test_a_registration_with_an_invalid_width_is_not_stated() -> None:
    cards = _served_cards(
        {
            "accelerator_count": 3,
            "accelerator_family": "H200",
            "checkpoint_precision": "fp8",
        },
        _bare_card("odd-width"),
    )
    assert cards == [_bare_card("odd-width")]
