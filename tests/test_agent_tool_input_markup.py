"""The DSML markup matcher and the per-response watch.

A structural opening is the block token followed by a real tag name. The bare
token is what a document, a test or a census writes when it names the format,
so it must not fire on its own. These cover the matcher's accepted openings, the
bare-token refusal, and the watch joining fragments into one tool input, since a
serve splits the argument at tokenizer boundaries and may split inside the token.
"""

from __future__ import annotations

import pytest

from imas_ambix.agent.tool_input_markup import (
    STRUCTURAL_OPENING,
    TOKEN,
    ToolInputMarkupGuard,
    ToolInputWatch,
    decode_json_string_escapes,
    find_structural_opening,
    messages_turn_key,
)

OPENINGS = (
    TOKEN + " calls",
    TOKEN + " invoke",
    TOKEN + " parameter",
    TOKEN + "	calls",
    TOKEN + "   invoke",
    TOKEN + "\nparameter",
)


def feed(watch: ToolInputWatch, chunks: list[str], index: int = 1) -> str | None:
    for chunk in chunks:
        watch.observe(
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "input_json_delta", "partial_json": chunk},
            }
        )
    return watch.matched_opening


@pytest.mark.parametrize("opening", OPENINGS)
def test_matcher_fires_on_every_structural_opening(opening: str) -> None:
    assert STRUCTURAL_OPENING.search(opening) is not None
    assert find_structural_opening(opening) is not None


@pytest.mark.parametrize(
    "text",
    (
        TOKEN,
        TOKEN + " ",
        TOKEN + ">",
        TOKEN + "/calls",
        TOKEN + " thinking",
        TOKEN + "callsetc",
        "DSML calls",
        "<DSML calls",
    ),
)
def test_matcher_does_not_fire_on_the_bare_token_without_a_tag_name(
    text: str,
) -> None:
    assert find_structural_opening(text) is None


@pytest.mark.parametrize("opening", OPENINGS)
def test_watch_fires_on_one_split_at_each_position(opening: str) -> None:
    text = '{"note": "' + opening + '>tail"}'
    for cut in range(len(text) + 1):
        watch = ToolInputWatch()
        assert feed(watch, [text[:cut], text[cut:]]) is not None, (
            "the watch missed a split at " + str(cut) + " in " + repr(text)
        )


@pytest.mark.parametrize("cut", tuple(range(len(TOKEN) + 1)))
def test_a_bare_token_split_inside_the_token_never_fires(cut: int) -> None:
    text = '{"note": "' + TOKEN + '"}'
    watch = ToolInputWatch()
    assert feed(watch, [text[:cut], text[cut:]]) is None


def test_json_escaped_opening_is_matched() -> None:
    escaped = '{"note": "\\u003c\\uff5cDSML\\uff5c invoke name=\\"Bash\\""}'
    decoded = decode_json_string_escapes(escaped)
    assert TOKEN + " invoke" in decoded
    watch = ToolInputWatch()
    assert feed(watch, [escaped]) is not None


def test_watch_joins_fragments_per_block_and_ignores_other_delta_types() -> None:
    watch = ToolInputWatch()
    watch.observe(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": TOKEN},
        }
    )
    assert watch.matched_opening is None
    watch.observe(
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "x", "name": "Bash"},
        }
    )
    assert feed(watch, ['{"command": "echo a < b"', "}"]) is None
    assert feed(watch, [TOKEN, ' parameter name="command"'], index=2) is not None


def test_guard_stops_a_turn_once_and_reports_its_first_retry() -> None:
    now = [0.0]
    guard = ToolInputMarkupGuard(clock=lambda: now[0], retention_s=3600.0)
    key = "turn-a"
    assert guard.classify(key) == "firing"
    guard.record_stop(key)
    assert guard.note_request(key) is True
    assert guard.note_request(key) is False
    assert guard.classify(key) == "pass-through"
    now[0] = 3601.0
    assert guard.classify(key) == "firing"
    assert guard.note_request(key) is False


def test_turn_key_ignores_every_field_outside_messages() -> None:
    first = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    same = {
        "model": "other",
        "max_tokens": 9,
        "messages": [{"role": "user", "content": "hi"}],
    }
    different = {"model": "m", "messages": [{"role": "user", "content": "bye"}]}
    assert messages_turn_key(first) == messages_turn_key(same)
    assert messages_turn_key(first) != messages_turn_key(different)
