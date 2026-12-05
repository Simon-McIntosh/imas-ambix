"""Golden renders and negative controls for the llm-watch view.

The fixtures are documents rather than files on disk: what the view takes is a
built document, and every figure in one is a fact some published source
measured. The goldens are the rendered text of those documents at 110 columns,
committed so a change to the view shows up as a diff rather than as a
plausible-looking screen.

Two of the fixtures carry the account and project keys by hand, because a
document's shapes are fixed here before every producer that fills them has
deployed -- the same reason a section's fixtures carry a key its own deploy
has not written yet.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from rich.text import Text

from imas_ambix.agent import lane_callers, live_panel
from imas_ambix.agent import llm_watch as lw
from imas_ambix.agent.request_receipts import SELF_ANSWERED_UPSTREAM
from imas_ambix.agent.watch_style import DASH, WIDTHS

GOLDEN_DIR = Path(__file__).parent / "golden" / "llm_watch"

VIEWER = "mcintos"


@pytest.fixture(autouse=True)
def _viewer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the viewer's login, which the detail table defaults to."""
    monkeypatch.setenv("USER", VIEWER)
    monkeypatch.setenv("LOGNAME", VIEWER)


# ── fixtures ─────────────────────────────────────────────────────────


def _live(**overrides: Any) -> dict[str, Any]:
    block: dict[str, Any] = {
        "file": "gpu-0003-deepseek-v4.1-flash-1291586.jsonl",
        "job_id": 1291586,
 # placeholder, replaced below
        "window_seconds": 45.0,
        "rows": 9,
        "state": "measured",
        "mean_running": 11.3,
        "engine_queue": 0.0,
        "pool_occupancy": 0.21,
        "generation_toks_per_s": 558.0,
        "per_stream_toks_per_s": 49.3,
        "prefill_toks_per_s": 2690.0,
        "cache_hit_rate": 0.95,
        "median_time_to_first_token_s": 0.6,
        "reason": None,
    }
    block.update(overrides)
    block["served_name"] = "deepseek-v4.1-flash"
    return block


def _lane(**overrides: Any) -> dict[str, Any]:
    block: dict[str, Any] = {
        "observed_at": "2026-10-23T04:40:55Z",
        "state": "measured",
        "stale": False,
        "age_seconds": 4.0,
        "suggested_shelf_life_seconds": 45,
        "model_id": "deepseek-v4.1-flash",
        "headroom": 4,
        "engine_headroom": 17,
        "availability_percent": 33.33,
        "kv_occupancy": 0.21,
        "mean_context": 144000,
        "concurrent_requests": 25,
        "preemptions": 0,
        "hicache_host": {
            "total_tokens": 8000000,
            "used_tokens": 7920000,
            "used_fraction": 0.99,
        },
        "admission": {
            "verdict": "congested",
            "headroom": 4,
            "waiting": 0,
            "oldest_wait_seconds": 22.0,
            "utilisation": {
                "width": 12,
                "margin": 1.25,
                "window": {
                    "seconds": 900.0,
                    "mean_in_service": 11.3,
                    "share_at_width": 0.682,
                    "median_gate_wait_seconds": 2.5,
                    "delivered_tokens_per_second": 558.0,
                    "plateau_tokens_per_second": 700.0,
                },
                "last_hour": {
                    "seconds": 3600.0,
                    "mean_in_service": 9.8,
                    "share_at_width": 0.51,
                    "median_gate_wait_seconds": 4.0,
                    "delivered_tokens_per_second": 470.0,
                    "plateau_tokens_per_second": 700.0,
                },
            },
        },
        "router_generation_gate": {
            "width": 12,
            "effective_width": 12,
            "in_flight": 12,
            "waiting": 23,
            "paused": False,
        },
        "worker_slots": {"worker_slots": 13, "live_runs": 20},
    }
    block.update(overrides)
    return block


def _bins(occupancy: list[float]) -> dict[str, Any]:
    bins = []
    for index, value in enumerate(occupancy):
        bins.append(
            {
                "start": f"2026-10-23T04:{index:02d}:00Z",
                "end": f"2026-10-23T04:{index + 1:02d}:00Z",
                "occupancy": value,
                "in_service": value,
                "requests": float(index),
                "gate_wait_p50_s": float(index % 7),
                "gate_wait_p95_s": float(index % 11),
            }
        )
    return {
        "state": "measured",
        "window_seconds": 1800.0,
        "bin_seconds": 60.0,
        "covered": True,
        "bins": bins,
    }


def _outcomes(completed: float, aborted: float, failed: float,
              expired: float) -> dict[str, Any]:
    return {
        "state": "measured",
        "window_seconds": 300.0,
        "covered": True,
        "completed": completed,
        "aborted": aborted,
        "failed": failed,
        "gate_expired": expired,
    }


def _account_row(account: str, sessions: int, runs: int, held: float,
                 share: float, wait: float = 2.0) -> dict[str, Any]:
    return {
        "account": account,
        "sessions": sessions,
        "runs": runs,
        "held": held,
        "in_service": held,
        "held_per_run": round(held / runs, 2) if runs else None,
        "mean_gate_wait_s": wait,
        "share": share,
    }


def _project_row(account: str, project: str, sessions: int, runs: int,
                 held: float, wait: float = 2.0) -> dict[str, Any]:
    return {
        "account": account,
        "project": project,
        "sessions": sessions,
        "runs": runs,
        "held": held,
        "in_service": held,
        "held_per_run": round(held / runs, 2) if runs else None,
        "mean_gate_wait_s": wait,
    }


def _session_row(account: str, project: str, session: str, runs: int,
                 held: float, wait: float = 2.0) -> dict[str, Any]:
    return {
        "session": session,
        "hosts": ["98dci4-srv-1006"],
        "clients": ["claude-code"],
        "account": account,
        "project": project,
        "runs": runs,
        "requests": float(runs),
        "held": held,
        "in_service": held,
        "waiting": 0.0,
        "held_per_run": round(held / runs, 2) if runs else None,
        "heaviest_run_held": round(held / runs, 2) if runs else None,
        "peak": runs,
        "mean_gate_wait_s": wait,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "share": 0.1,
    }


def _callers(*, accounts: list[dict[str, Any]], projects: list[dict[str, Any]],
             sessions: list[dict[str, Any]],
             occupancy: list[float] | None = None,
             outcomes: dict[str, Any] | None = None) -> dict[str, Any]:
    measured = sum(row["held"] for row in accounts)
    return {
        "state": "measured",
        "window_seconds": 300.0,
        "window_start": "2026-10-23T04:35:55Z",
        "window_end": "2026-10-23T04:40:55Z",
        "basis": "finished requests; one still waiting or generating is absent "
                 "until it ends",
        "covered": True,
        "held": round(measured, 2),
        "accounts": accounts,
        "projects": projects,
        "callers": sessions,
        "history": _bins(occupancy or [0.0] * 30),
        "outcomes": outcomes or _outcomes(412.0, 3.0, 0.0, 0.0),
    }


ENDPOINT = {
    # The map the publishing side writes, key for key: the key is the engine id,
    # which shortens the cluster component out of the host, and the value is the
    # repository and the commit the engine id was loaded from.
    "checkpoints": {
        "gpu-0003.iter.org:18810":
            "deepseek-ai/DeepSeek-V4.1-Flash-1017@"
            "1bae0e1088993b9b82de08f59de5be5a34e42170",
    },
    "endpoints": [
        {
            "accelerator_count": 4,
            "accelerator_family": "H200",
            "checkpoint_precision": "mxfp4+fp8",
            "host": "98dci4-gpu-0003.iter.org",
            "max_context": 262144,
            "model_id": "deepseek-v4.1-flash",
            "port": 18810,
        }
    ]
}

LEDGER = [
    {
        "label": "1 hour",
        "period": 3600.0,
        "covered": 3600.0,
        "tokens_in": 231700000.0,
        "cached": 227000000.0,
        "tokens_out": 1150000.0,
        "utilisation": 97.0,
        "mean_running": 11.6,
        "cost": 7.45,
    },
    {
        "label": "1 day",
        "period": 86400.0,
        "covered": 43200.0,
        "tokens_in": 3312000000.0,
        "cached": 3180000000.0,
        "tokens_out": 18200000.0,
        "utilisation": 96.0,
        "mean_running": 11.5,
        "cost": 131.02,
    },
]


#: The lane document the router published on 2026-10-23T07:44:34Z, copied
#: key for key and value for value. It is here rather than read at test time so
#: the check runs against a document the deployment is known to write, and so a
#: lane that publishes nothing this morning does not turn the check green.
TODAYS_LANE: dict[str, Any] = {
    "observed_at": "2026-10-23T07:44:34Z",
    "state": "measured",
    "model_id": "deepseek-v4.1-flash",
    "suggested_shelf_life_seconds": 45,
    "headroom": 8,
    "engine_headroom": 23,
    "availability_percent": 66.67,
    "kv_occupancy": 0.13,
    "mean_context": 130000,
    "concurrent_requests": 27,
    "preemptions": None,
    "hicache_host": {
        "total_tokens": 8000000,
        "used_tokens": 7999744,
        "used_fraction": 0.999968,
    },
    "admission": {
        "headroom": 8,
        "verdict": "admit",
        "live_runs": 19,
        "observed_seconds": 900.0,
        "requests_per_run": 0.297,
        "worker_slots": 9,
        "fair_share": 6,
        "borrow_reserve": 2,
        "active_sessions": 6,
        "new_session_worker_slots": 9,
    },
    "router_generation_gate": {
        "width": 12,
        "effective_width": 12,
        "in_flight": 4,
        "waiting": 0,
        "paused": False,
        "width_mode": "auto",
        "reason": None,
    },
}


def one_engine_fixture() -> dict[str, Any]:
    """One account, three projects, one engine: the base reading."""
    return {
        "lane": _lane(),
        "live": _live(),
        "callers": _callers(
            accounts=[_account_row("mcintos", 3, 14, 9.4, 1.0)],
            projects=[
                _project_row("mcintos", "power-convertor", 1, 6, 5.0),
                _project_row("mcintos", "reckon", 1, 5, 3.0),
                _project_row("mcintos", "nova", 1, 3, 1.4),
            ],
            sessions=[
                _session_row("mcintos", "power-convertor", "b52968d9-abcd",
                             6, 5.0),
            ],
            occupancy=[0.0] * 14 + [3.0, 4.0, 6.0, 8.0, 9.0, 7.0, 5.0] + [2.0] * 9,
        ),
        "engine": ENDPOINT,
        "checkpoints": ENDPOINT["checkpoints"],
        "ledger": LEDGER,
    }


def three_project_fixture() -> dict[str, Any]:
    """Three projects, which is under the fold: no ``+N more`` row."""
    return one_engine_fixture()


def eight_project_fixture() -> dict[str, Any]:
    """The viewer's account holds eight projects, so six list and two fold."""
    projects = [
        _project_row("mcintos", "power-convertor", 4, 11, 7.0),
        _project_row("mcintos", "reckon", 2, 3, 2.0),
        _project_row("mcintos", "nova", 1, 1, 1.0),
        _project_row("mcintos", "imas-codex", 1, 1, 0.4),
        _project_row("mcintos", "imas-ambix", 1, 1, 0.3),
        _project_row("mcintos", "dotfiles", 1, 1, 0.2),
        _project_row("mcintos", "serving-record-warehouse", 1, 1, 0.2),
        _project_row("mcintos", "ambix-bench", 1, 1, 0.1),
    ]
    return {
        "lane": _lane(),
        "live": _live(),
        "callers": _callers(
            accounts=[
                _account_row("mcintos", 11, 23, 12.4, 0.99),
                _account_row("llealsa", 1, 2, 0.1, 0.01, wait=0.0),
                _account_row(lw.UNATTRIBUTED, 2, 0, 0.0, 0.0),
            ],
            projects=projects + [
                _project_row("llealsa", "nova", 1, 2, 0.1, wait=0.0),
            ],
            sessions=[
                _session_row("mcintos", "power-convertor", "b52968d9-abcd",
                             11, 7.0),
                _session_row("llealsa", "nova", "efd0ee8c-1234", 2, 0.1),
            ],
            occupancy=[0.0] * 10 + [4.0, 7.0, 9.0, 12.0, 12.0, 11.0] + [3.0] * 14,
            outcomes=_outcomes(412.0, 3.0, 0.0, 0.0),
        ),
        "engine": ENDPOINT,
        "checkpoints": ENDPOINT["checkpoints"],
        "ledger": LEDGER,
    }


def unavailable_live_fixture() -> dict[str, Any]:
    """A missing receipts directory: one line naming the reason, no zeros."""
    document = one_engine_fixture()
    document["live"] = {
        "file": None,
        "job_id": None,
        "served_name": None,
        "window_seconds": 45.0,
        "rows": 0,
        "state": "unavailable",
        "mean_running": None,
        "engine_queue": None,
        "pool_occupancy": None,
        "generation_toks_per_s": None,
        "per_stream_toks_per_s": None,
        "prefill_toks_per_s": None,
        "cache_hit_rate": None,
        "median_time_to_first_token_s": None,
        "reason": "no raw receipt file with a readable row",
    }
    return document


def empty_account_fixture() -> dict[str, Any]:
    """The base reading, asked about an account that holds nothing."""
    return one_engine_fixture()


# ── goldens ──────────────────────────────────────────────────────────


def _golden(name: str) -> str:
    return (GOLDEN_DIR / f"{name}.txt").read_text(encoding="utf-8")


def _written_sources(tmp_path: Path) -> list[str]:
    """The console script's source arguments, pointing at written fixtures.

    A command-line test must not read the live site: the run would then depend
    on which engine happens to be serving, and the fixtures it wrote are the
    only documents the assertions are about.
    """
    lane = tmp_path / "lane.json"
    lane.write_text(json.dumps(_lane()), encoding="utf-8")
    endpoints = tmp_path / "endpoints.json"
    endpoints.write_text(json.dumps(ENDPOINT), encoding="utf-8")
    watch = tmp_path / "watch.json"
    watch.write_text(json.dumps({"published_at": "2026-10-23T04:40:55Z",
                                 "ledger": LEDGER}), encoding="utf-8")
    record = tmp_path / "requests"
    record.mkdir()
    return [
        "--record", str(record),
        "--lane", str(lane),
        "--endpoints", str(endpoints),
        "--watch", str(watch),
    ]


def render(document: dict[str, Any], **kwargs: Any) -> str:
    return lw.render_text(document, width=lw.GOLDEN_WIDTH, **kwargs)


_ACCOUNT_NAMES = {VIEWER, "llealsa", lw.UNATTRIBUTED}


def _cells(line: str) -> list[str]:
    """The figures on one row."""
    return line.split()


def _accounts_region(text: str) -> str:
    """The accounts section alone: its title up to the projects title."""
    return text.split("accounts ", 1)[1].split("projects ", 1)[0]


def _coloured(renderable: Any) -> str:
    """*renderable* as terminal text with its colour codes, unlike a golden."""
    import io

    from rich.console import Console

    buffer = io.StringIO()
    Console(file=buffer, force_terminal=True, color_system="standard",
            width=lw.GOLDEN_WIDTH, highlight=False).print(
        renderable, soft_wrap=False
    )
    return buffer.getvalue()


def _cell_colour(text: str, cell: str) -> str:
    """The colour class the *cell* figure was drawn in."""
    import re

    match = re.search(r"\x1b\[([0-9;]*)m" + re.escape(cell), text)
    assert match, f"{cell} is not drawn in any colour:\n{text}"
    return match.group(1)


@pytest.mark.parametrize(
    ("name", "factory", "kwargs"),
    [
        ("one_engine", one_engine_fixture, {}),
        ("two_accounts", eight_project_fixture, {}),
        ("three_projects", three_project_fixture, {}),
        ("sessions", eight_project_fixture, {"sessions": True}),
        ("account_llealsa", eight_project_fixture, {"account": "llealsa"}),
        ("unavailable_live", unavailable_live_fixture, {}),
        ("account_empty", empty_account_fixture, {"account": "llealsa"}),
        # The unattributed account has a row in the accounts table and no
        # project rows at all, so its detail table is the one-line refusal
        # rather than an empty table -- a case the account level exists to make
        # visible and a session-built table would drop entirely.
        ("unattributed", eight_project_fixture, {"account": lw.UNATTRIBUTED}),
    ],
)
def test_render_matches_its_golden(
    name: str, factory: Any, kwargs: dict[str, Any]
) -> None:
    assert render(factory(), **kwargs) == _golden(name)


def test_per_worker_cell_takes_the_serve_panels_colour() -> None:
    """40 tok/s is the per-worker reference, which the serve panel calls green.

    The cell is ramped against a share of what one worker can have, not against
    an absolute rate, so the same figure takes the same colour on both tools.
    Ramping the raw rate instead would call this reading -- the reference rate,
    the best a single stream does on this deployment -- yellow.
    """
    assert lw.PER_WORKER_REF == 40.0
    at_reference = _coloured(
        lw.serving_band({}, _live(per_stream_toks_per_s=40.0))
    )
    assert "32" in _cell_colour(at_reference, "40.0").split(";")
    # Half the reference is 50 percent of it, under the 60 the ramp calls
    # healthy and over the 30 it calls poor.
    at_half = _coloured(lw.serving_band({}, _live(per_stream_toks_per_s=20.0)))
    assert "33" in _cell_colour(at_half, "20.0").split(";")


def test_a_full_gate_and_a_queue_as_deep_as_the_gate_are_both_green() -> None:
    """A lane is doing well when every slot is taken and as much work waits.

    Requests in use are coloured as a utilisation, so a full gate is green and
    a nearly idle one is red. The queue is measured against the gate's width:
    green once at least a width of requests wait, yellow from half a width,
    and red below, because a deep queue is what keeps the cards busy.
    """
    def gate(in_flight: int, waiting: int) -> dict[str, Any]:
        return {"router_generation_gate": {
            "effective_width": 12, "in_flight": in_flight, "waiting": waiting}}

    def colour(lane: dict[str, Any], figure: str) -> list[str]:
        band = _coloured(lw.serving_band(lane, _live()))
        return _cell_colour(band, figure).split(";")

    assert "32" in colour(gate(12, 13), "12/12")
    assert "32" in colour(gate(12, 13), "13")
    assert "33" in colour(gate(12, 7), "7")
    assert "31" in colour(gate(12, 4), "4")
    assert "31" in colour(gate(2, 0), "2/12")


def _figure_row(text: str, figure: str) -> list[str]:
    """The serve band's figure row, found by a figure it carries."""
    lines = text.splitlines()
    index = next(i for i, line in enumerate(lines) if figure in line)
    return _cells(lines[index])


def test_the_lane_row_shows_the_window_beside_the_instant() -> None:
    """An instant count below the width no longer reads as an idle lane.

    The document fed here is the one the done-when names: seven requests in
    service now against a width of twelve, a window mean of 11.1, a median
    gate wait of 2.5 s and nothing waiting now. All four values appear on the
    row, with no row of instant or window labels above the column names.
    """
    document = one_engine_fixture()
    document["lane"]["router_generation_gate"].update(
        {"in_flight": 7, "waiting": 0}
    )
    document["lane"]["admission"]["utilisation"]["window"].update(
        {"mean_in_service": 11.1, "median_gate_wait_seconds": 2.5}
    )

    text = render(document)
    values = _figure_row(text, "7/12")

    assert values[:7] == ["7/12", "11.1", "0", "2.5", "558", "49.3", "80"]
    assert not any(
        line.split() and set(line.split()) <= {"instant", "window"}
        for line in text.splitlines()
    )


def test_a_lane_without_a_window_draws_dashes_and_says_so() -> None:
    """The negative control: no window is unavailable, never an empty one.

    A lane document that published no utilisation block cannot support a
    window and says so on its own line. The instant figures are unaffected,
    and the window columns carry a dash rather than a zero, which would read
    as a window that measured nothing in service.
    """
    document = one_engine_fixture()
    del document["lane"]["admission"]["utilisation"]

    text = render(document)
    values = _figure_row(text, "12/12")

    assert "window unavailable" in text
    assert values[:7] == ["12/12", DASH, "23", DASH, "558", "49.3", DASH]


def test_a_published_lane_document_fills_the_memory_band() -> None:
    """The capacity figures reach the band through the lane block.

    The fixture is a copy of the lane document the router published today,
    keys and values unchanged, so the test exercises the copy the live render
    depends on rather than a document shaped to suit the view.
    """
    lane = live_panel.lane_block(
        TODAYS_LANE, now=datetime.fromisoformat(TODAYS_LANE["observed_at"])
    )
    document = one_engine_fixture()
    document["lane"] = lane
    row = render(document).split("kv pool %", 1)[1].splitlines()[1]
    # kv pool is the engine's own counter; the three beside it are the lane
    # document's, and the palette never showed values for any of them before.
    assert _cells(row) == [
        "██░░░░░░░", "21", "█████████", "100", "█████████", "95", "130k", "27", "—",
    ]
    # The same render with the copy removed is the state this test exists to
    # catch: every figure the block fails to carry reads as a dash, not a zero.
    for key in ("hicache_host", "mean_context", "concurrent_requests"):
        del lane[key]
    bare = render(document).split("kv pool %", 1)[1].splitlines()[1]
    assert _cells(bare) == ["██░░░░░░░", "21", "—", "█████████", "95", "—", "—", "—"]


def test_head_line_names_the_checkpoint_the_served_engine_loaded() -> None:
    """The head line states which weights answered, not just the served name.

    The served name is unchanged across this lane's weights-only rotation, so a
    head line carrying only the name reads identically before and after it. The
    label comes from the endpoint document's map, where the repository's last
    path part and a short commit say which release is loaded.
    """
    assert "DeepSeek-V4.1-Flash-1017@1bae0e10" in render(one_engine_fixture())


def test_checkpoint_lookup_uses_the_engines_registry_id() -> None:
    """The lookup keys on the engine id, never on the host the entry carries.

    The map is written by the side that registers the serve, so its keys are
    built by the registry's engine-id function, which shortens the cluster
    component out of the host. A lookup built from the raw host would still be
    a plausible-looking string and would miss every entry, so this asserts both
    halves: the served engine's entry resolves, and the same entry keyed by the
    raw host does not.
    """
    from imas_ambix.agent.registry import _engine_id

    assert _engine_id("98dci4-gpu-0003.iter.org", 18810) == "gpu-0003.iter.org:18810"
    assert lw.checkpoint_label(one_engine_fixture()) == (
        "DeepSeek-V4.1-Flash-1017@1bae0e10"
    )
    raw = one_engine_fixture()
    recorded = ENDPOINT["checkpoints"]["gpu-0003.iter.org:18810"]
    raw["checkpoints"] = {"98dci4-gpu-0003.iter.org:18810": recorded}
    assert lw.checkpoint_label(raw) is None


def test_no_checkpoints_map_renders_checkpoint_unrecorded() -> None:
    """A document recording no checkpoint says so in yellow, never blank.

    A blank would read as "no checkpoint applies", and the view would look the
    same as one that simply dropped the label.
    """
    document = one_engine_fixture()
    del document["checkpoints"]
    head = lw.head_line(document)
    assert "[yellow]checkpoint unrecorded[/]" in head
    assert "checkpoint unrecorded" in lw.render_text(document)
    assert "33" in _cell_colour(_coloured(Text.from_markup(head)),
                                "checkpoint").split(";")
    # An empty map is the same absence, not a recorded checkpoint under no key.
    document["checkpoints"] = {}
    assert lw.checkpoint_label(document) is None


def test_document_build_reads_the_endpoint_document_the_site_declares(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no path given, the build reads the site's own endpoint document.

    The command line takes an override for a test or a one-off, but the live
    view is launched with none: a build that only read the argument would carry
    no endpoint entry and no checkpoints map at all.
    """
    endpoints = tmp_path / "endpoints.json"
    endpoints.write_text(json.dumps(ENDPOINT), encoding="utf-8")
    monkeypatch.setenv("AMBIX_AGENT_ENDPOINT_DOCUMENT", str(endpoints))
    watch = tmp_path / "watch.json"
    watch.write_text(json.dumps({"ledger": LEDGER}), encoding="utf-8")
    record = tmp_path / "requests"
    record.mkdir()
    document = lw.build_document(
        record_dir=record,
        lane_path=tmp_path / "lane.json",
        watch_path=watch,
        queue_dir=tmp_path / "absent",
    )
    assert "queue" not in document
    assert document["checkpoints"] == ENDPOINT["checkpoints"]
    assert document["engine"]["endpoints"] == ENDPOINT["endpoints"]


def test_document_build_reads_the_default_published_watch_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no watch path given, the build reads the publisher's own default.

    The live view is launched with no argument, so its ledger block can only
    arrive through the path the publisher writes. The build must resolve that
    path through the resolver the publisher actually offers: naming the output
    of the published ledger was an attribute that does not exist, and reaching
    for it raised on every refresh of the live view.
    """
    endpoints = tmp_path / "endpoints.json"
    endpoints.write_text(json.dumps(ENDPOINT), encoding="utf-8")
    monkeypatch.setenv("AMBIX_AGENT_ENDPOINT_DOCUMENT", str(endpoints))
    published = tmp_path / "watch.json"
    published.write_text(
        json.dumps({"ledger": LEDGER, "published_at": "2026-10-27T09:00:00Z"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(lw.watch_publish, "default_output_path", lambda: published)
    record = tmp_path / "requests"
    record.mkdir()
    document = lw.build_document(
        record_dir=record,
        lane_path=tmp_path / "lane.json",
        queue_dir=tmp_path / "absent",
    )
    assert document["ledger"] == LEDGER
    assert document["ledger_published_at"] == "2026-10-27T09:00:00Z"


def test_an_engine_other_than_the_served_one_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--engine`` cannot be silently ignored: this view renders one engine.

    Rendering another engine's id over this document's figures would label the
    served engine's numbers with the name of one that did not produce them,
    which is worse than refusing the request.
    """
    sources = _written_sources(tmp_path)
    with pytest.raises(SystemExit) as exit_:
        lw.main(["--engine", "glm-5.3", *sources])
    assert exit_.value.code == lw.REFUSED_ENGINE_STATUS
    # The refusal names the engine that is served -- the id a client sends,
    # which is what the caller mistyped, not the profile slug or file name.
    assert "deepseek-v4.1-flash" in capsys.readouterr().err
    # The served engine's own id is accepted, and so is naming none at all.
    assert lw.main(["--engine", "deepseek-v4.1-flash", *sources]) == 0
    assert lw.main(list(sources)) == 0


def test_no_line_exceeds_the_terminal_width() -> None:
    documents = [
        one_engine_fixture(),
        eight_project_fixture(),
        unavailable_live_fixture(),
    ]
    for document in documents:
        for width in WIDTHS:
            text = lw.render_text(document, width=width)
            over = [line for line in text.splitlines() if len(line) > width]
            assert not over, f"line over {width} columns:\n" + "\n".join(over)


def test_the_page_is_one_unframed_column_that_fits_every_width() -> None:
    """No line is framed or cut, and the sections come in reading order."""
    for width in WIDTHS:
        lines = lw.render_text(eight_project_fixture(), width=width).splitlines()
        assert all(len(line) <= width for line in lines)
        assert not any(mark in line for line in lines for mark in "│╭╰")
        titles = [line.split()[0] for line in lines if line[:1].islower()]
        assert [t for t in titles if t in
                ("lane", "accounts", "projects", "activity", "ledger")] == [
            "lane", "accounts", "projects", "activity", "ledger"]


def test_no_label_is_cut_at_the_narrowest_page() -> None:
    """At 80 columns a table drops columns before it cuts one."""
    for factory in (one_engine_fixture, three_engine_fixture):
        text = lw.render_text(factory(), width=80)
        labels = [line for line in text.splitlines()
                  if "tok/s" in line or "tok in" in line or "kv pool" in line]
        assert labels
        assert not any("…" in line for line in labels)


def test_a_full_ledger_period_is_drawn_as_healthy() -> None:
    """A lane is paid for whether or not it is used, so full use is green."""
    full = _coloured(lw.ledger_table(
        [dict(LEDGER[0], mean_running=12.0)], slots=12))
    assert "32" in _cell_colour(full, "████").split(";")
    idle = _coloured(lw.ledger_table(
        [dict(LEDGER[0], mean_running=1.2, cached=0.0)], slots=12
    ))
    assert "31" in _cell_colour(idle, "░░░░").split(";")


def test_ledger_use_is_requests_running_over_the_width_not_the_cards() -> None:
    """A period one request in twelve full reads 8, whatever the cards read.

    The card figure is left at 98, as a card reads with a single request
    generating; the column must follow the running mean and draw a dash when
    it has no width to read that mean against.
    """
    import io

    from rich.console import Console

    def last_row(table: Any) -> list[str]:
        buffer = io.StringIO()
        Console(file=buffer, width=lw.GOLDEN_WIDTH, highlight=False).print(table)
        return _cells(buffer.getvalue().rstrip().splitlines()[-1])

    row = dict(LEDGER[0], utilisation=98.0, mean_running=1.0, cached=0.0)
    cells = last_row(lw.ledger_table([row], slots=12))
    assert "8" in cells and "98" not in cells
    unsized = last_row(lw.ledger_table([row]))
    assert "98" not in unsized and "8" not in unsized


def test_the_lane_leads_with_requests_in_use_and_its_rates() -> None:
    """Each instant figure is drawn beside the window figure it is read with.

    The live band opens on its column names, with no row of instant or window
    labels above them: the names alone say what each figure is.
    """
    lines = render(one_engine_fixture()).splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("live"))
    assert lines[at].split()[1:] == [
        "in", "use", "mean", "waiting", "median", "s", "tok/s",
        "/stream", "deliv", "%", "held", "prefill/s", "ttft", "s",
    ]
    assert "instant" not in lines[at - 1].split()


def test_in_use_is_requests_generating_and_never_the_queue() -> None:
    """A queue at the gate does not turn the first figure negative.

    The lane document's headroom subtracts the waiting requests, so a full
    gate with a queue publishes a negative room; the view draws what is in
    use over the width, and the queue beside it.
    """
    document = one_engine_fixture()
    document["lane"]["headroom"] = -85
    document["lane"]["router_generation_gate"].update(
        in_flight=16, effective_width=16, waiting=85
    )
    lines = render(document).splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("live"))
    assert lines[at + 1].split()[0] == "16/16"
    # The count waiting now stands two columns on from the in-use figure: the
    # window mean sits between them.
    assert lines[at + 1].split()[2] == "85"
    assert "-85" not in "\n".join(lines)


def test_requests_the_engine_holds_are_a_column_beside_the_queue() -> None:
    def queued(document: dict[str, Any]) -> str:
        lines = render(document).splitlines()
        at = next(i for i, line in enumerate(lines) if line.startswith("live"))
        # ``held`` is the seventh column of the row, and the label row's word
        # positions are not column positions: a label such as ``median s`` is
        # two words, so the column is named by its position here.
        assert "held" in lines[at].split()
        return lines[at + 1].split()[7]

    document = one_engine_fixture()
    document["live"]["engine_queue"] = 0.0
    assert queued(document) == "0"
    document["live"]["engine_queue"] = 3.0
    assert queued(document) == "3"


def test_a_full_host_tier_is_not_drawn_as_an_alarm() -> None:
    """The host tier is a cache: full is its steady state, so it is never red."""
    lane = {"hicache_host": {"used_fraction": 0.9995}}
    band = _coloured(lw.memory_band(lane, _live()))
    assert "100" in band
    assert "\x1b[31m" not in band


def test_accounts_table_reads_the_account_level() -> None:
    """The accounts table totals accounts, not one row per session.

    A session reports the account its rows most often named, so a table built
    from the sessions would list one account once per session and would drop
    every request whose row carried no session. The level's own row count and
    its session total are the two things a session-built table cannot
    reproduce.
    """
    document = eight_project_fixture()
    text = render(document)
    # One row per account, in the order the level lists them. A table built
    # from the sessions would carry the viewer's account once per session --
    # the fixture holds two -- and would lose the unattributed row, whose
    # requests named no session at all.
    rows = [_cells(line)[0] for line in _accounts_region(text).splitlines()
            if _cells(line) and _cells(line)[0] in _ACCOUNT_NAMES]
    assert rows == ["mcintos", "llealsa", "unattributed"]
    # The heading is the document's own window rather than a label the view
    # restates, so a document with a different window heads itself differently.
    wider = eight_project_fixture()
    wider["callers"]["window_seconds"] = 1800.0
    assert "accounts 5m" in text
    assert "accounts 30m" in render(wider)


def test_the_in_use_columns_leave_out_time_queued_at_the_gate() -> None:
    """An account's in use is its admitted requests, and its share follows.

    The level's ``held`` also counts the time requests queued, so a full gate
    with a queue behind it would list accounts whose in-use totals more than
    the width. The row is given a held figure well above its admitted one, and
    the view must print the admitted one and take the share from it.
    """
    document = eight_project_fixture()
    accounts = document["callers"]["accounts"]
    for row in accounts:
        row["held"] = row["in_service"] + 7.0
    text = render(document)
    cells = {
        _cells(line)[0]: _cells(line)
        for line in _accounts_region(text).splitlines()
        if _cells(line) and _cells(line)[0] in _ACCOUNT_NAMES
    }
    total = sum(row["in_service"] for row in accounts)
    for row in accounts:
        printed = cells[row["account"]]
        assert printed[3] == f"{row['in_service']:.1f}"
        assert f"{100.0 * row['in_service'] / total:.0f}" in " ".join(printed[5:])


def test_eight_project_fixture_folds_two_rows() -> None:
    """The fold row carries the folded projects' summed in-use.

    The assertion is on the row itself rather than on the figure appearing
    somewhere in the render: every project row's in-use is a small number, so
    a bare ``"0.3" in text`` would pass with the fold row deleted and 0.3
    elsewhere, which is the state this test exists to catch.
    """
    text = render(eight_project_fixture())
    folds = [line for line in text.splitlines()
             if _cells(line)[:2] == ["+2", "more"]]
    assert len(folds) == 1
    # The row reads ``+2 more`` and the summed in-use, and nothing else: a
    # sum of per-run rates would not be a rate of anything, so the fold
    # carries no sessions, runs or per-run figure.
    assert _cells(folds[0]) == ["+2", "more", "0.3"]


def test_three_project_fixture_has_no_fold_row() -> None:
    text = render(three_project_fixture())
    assert "more" not in text


def test_unavailable_live_entry_renders_one_line_and_no_figures() -> None:
    """A missing receipt file is a stated reason, never a row of zeros.

    The receipt-only figures are dashes under a line naming the reason, never
    zeroed: a zero is a measurement, and this document makes none. The
    requests in use and the window figures are the lane document's and still
    stand, which is the paired row doing its work: a dead receipt file no
    longer blinds the reader to what the gate carried over its window.
    """
    text = render(unavailable_live_fixture())
    assert "live entry unavailable" in text
    assert "no raw receipt file with a readable row" in text
    lines = text.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("live"))
    values = lines[at + 1].split()
    assert values[3:6] == ["2.5", DASH, DASH]
    assert values[6:] == ["80", DASH, DASH, DASH]


def test_an_account_holding_nothing_renders_one_line() -> None:
    """An account absent from the window gets one dim line, not a table."""
    text = render(empty_account_fixture(), account="llealsa")
    assert "llealsa holds nothing in the window" in text
    assert "per run" not in text.split("llealsa holds nothing")[-1]


def test_live_flag_refreshes_every_five_seconds() -> None:
    """``--live`` re-renders on the declared cadence, five seconds apart."""
    assert lw.LIVE_REFRESH_SECONDS == 5.0
    ticks: list[float] = []
    calls: list[int] = []
    for _ in lw.refresh_loop(lambda: calls.append(1), ticks=3,
                             sleep=ticks.append):
        pass
    assert len(calls) == 3
    assert ticks == [5.0, 5.0]


def test_the_view_is_live_in_a_terminal_and_one_reading_elsewhere() -> None:
    """A terminal refreshes unless told ``--once``; a pipe prints one reading."""
    live = lw.live_by_default
    assert live(False, False, False, True)
    assert not live(False, True, False, True)
    assert not live(False, False, False, False)
    assert live(True, False, False, False)
    assert not live(False, False, True, True)
    assert live(True, False, True, True)


def test_a_live_refresh_stamps_the_moment_it_rendered() -> None:
    """Each live pass says when it ran, so the cadence is checkable."""
    moment = datetime(2026, 10, 27, 10, 20, 5, tzinfo=UTC)
    assert lw.refresh_stamp(moment) == "# refreshed 2026-10-27T10:20:05Z"


def test_console_script_is_declared() -> None:
    """The view is reachable as ``llm-watch``, not only as a module."""
    import tomllib

    root = Path(__file__).resolve().parents[1]
    with (root / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)
    scripts = project["project"]["scripts"]
    assert scripts.get("llm-watch") == "imas_ambix.agent.llm_watch:main"


def test_json_document_is_serialisable() -> None:
    document = one_engine_fixture()
    assert json.loads(json.dumps(document, default=str))["lane"]["model_id"]


# ── several engines ──────────────────────────────────────────────────

#: The engine ids a three-engine lane publishes: three nodes, two models, and a
#: router in front of all three. The host each id names is what the engines
#: table shows beside the model, so a node with two models on it is two rows.
GPU3 = "98dci4-gpu-0003.iter.org:18810"
GPU1 = "98dci4-gpu-0001.iter.org:18812"
B300 = "98dci4-b300-0001.iter.org:18814"


def _engine_entry(engine: str, model: str, *, running: float,
                  available: float, kv_pool: float, queue: float = 0.0,
                  tok_s: float = 812.0, per_stream: float = 41.0,
                  ttft: float = 0.8) -> dict[str, Any]:
    """One row of the engines table, as the pool document publishes it."""
    return {
        "engine": engine,
        "engine_id": engine,
        "model": model,
        "host": engine.split(":", 1)[0],
        "running": running,
        "router_q": queue,
        "tok_s": tok_s,
        "per_stream": per_stream,
        "ttft": ttft,
        "kv_pool": kv_pool,
        "available": available,
        "live": _live(mean_running=running, generation_toks_per_s=tok_s,
                      per_stream_toks_per_s=per_stream),
        "gate": {
            "model_id": model,
            "observed_at": "2026-10-23T07:44:34Z",
            "kv_occupancy": kv_pool,
            "availability_percent": available,
            "concurrent_requests": 20,
            "preemptions": 0,
            "router_generation_gate": {
                "width": 12, "effective_width": 12, "in_flight": 4,
                "waiting": 0, "paused": False,
            },
            "admission": {"verdict": "admit", "oldest_wait_seconds": 1.0},
            "headroom": 8,
            "worker_slots": {"worker_slots": 9},
        },
    }


def three_engine_fixture() -> dict[str, Any]:
    """Three engines, two models, and a ledger priced per model.

    Everything the one-engine fixture carries is carried through, with the
    engine dimension added where the record publishes one: the per-account
    split, one history line and one outcomes line per engine, and the model
    each ledger row is priced for.
    """
    document = one_engine_fixture()
    document["router"] = "http://98dci4-gpu-0003.iter.org:18802"
    document["engines"] = [
        _engine_entry(GPU3, "deepseek-v4.1-flash", running=9.0, available=64.0,
                      kv_pool=0.41),
        _engine_entry(GPU1, "deepseek-v4.1-flash", running=4.0, available=81.0,
                      kv_pool=0.22, tok_s=402.0, per_stream=38.0, ttft=1.1),
        _engine_entry(B300, "glm-5.3", running=2.0, available=93.0,
                      kv_pool=0.09, queue=1.0, tok_s=210.0, per_stream=33.0,
                      ttft=1.6),
    ]
    callers = document["callers"]
    callers["engines"] = sorted([GPU3, GPU1, B300, SELF_ANSWERED_UPSTREAM])
    callers["accounts"][0]["held_by_engine"] = {
        GPU3: 5.6, B300: 2.4, SELF_ANSWERED_UPSTREAM: 1.4,
    }
    for row in callers["projects"]:
        share = {"power-convertor": {GPU3: 4.0, B300: 1.0},
                 "reckon": {GPU3: 1.4, SELF_ANSWERED_UPSTREAM: 1.4},
                 "nova": {B300: 1.4}}.get(row["project"], {GPU3: 1.0})
        row["held_by_engine"] = share
    for row in callers["callers"]:
        row["held_by_engine"] = {GPU3: 4.0, B300: 1.0}
    bins = callers["history"]["bins"]
    callers["history"]["engines"] = [
        {"engine": GPU3, "bins": bins},
        {"engine": B300, "bins": _bins([0.0] * 28 + [1.0, 1.0])["bins"]},
    ]
    callers["outcomes"]["by_engine"] = [
        {"engine": GPU3, "completed": 380.0, "aborted": 3.0, "failed": 0.0,
         "gate_expired": 0.0},
        {"engine": B300, "completed": 32.0, "aborted": 0.0, "failed": 0.0,
         "gate_expired": 0.0},
    ]
    document["ledger"] = [
        {**row, "model": model}
        for row in LEDGER
        for model in ("deepseek-v4.1-flash", "glm-5.3")
    ]
    return document


def test_a_three_engine_document_is_drawn_with_its_router_and_table() -> None:
    text = render(three_engine_fixture())
    lines = text.splitlines()

    router = lines[0]
    assert router.startswith("router")
    assert "18802" in router
    assert "3 servers" in router and "3 engines" in router and "2 models" in router
    # One row per engine, naming the model it serves and the id it answers on.
    for engine, model in ((GPU3, "deepseek-v4.1-flash"),
                          (GPU1, "deepseek-v4.1-flash"), (B300, "glm-5.3")):
        display = lw._engine_display(engine)
        rows = [line for line in lines if display in line]
        assert rows and model in rows[0], display
    # The account detail gains the column, which the one-engine view lacks.
    assert any("engine" in line and "sessions" in line for line in lines)
    single = render(one_engine_fixture()).splitlines()
    assert not any("engine" in line and "sessions" in line for line in single)


def test_the_account_detail_engine_column_names_the_dominant_engine() -> None:
    text = render(three_engine_fixture(), account="mcintos")
    lines = text.splitlines()
    head = next(
        index for index, line in enumerate(lines)
        if "sessions" in line and "engine" in line
    )
    body = []
    for line in lines[head + 1:]:
        if not line.strip():
            break
        body.append(_cells(line))
    engines = [row[1] for row in body if len(row) > 3]
    assert engines[0] == "gpu-0003:18810"
    assert set(engines) == {"gpu-0003:18810", "b300-0001:18814"}


def test_each_engine_carries_its_own_history_and_outcomes_line() -> None:
    text = render(three_engine_fixture())
    lines = text.splitlines()

    title = next(index for index, line in enumerate(lines)
                 if "activity" in line)
    assert "strips 30m" in lines[title] and "counts 5m" in lines[title]
    labels = _cells(lines[title + 1])
    assert labels[:4] == ["in", "flight", "gate", "wait"]
    assert labels[4:] == ["done", "aborted", "failed", "expired"]
    # Each row is its two strips, then how its requests ended.
    total, first, second = (_cells(line) for line in lines[title + 2:title + 5])
    assert total[:2] == ["all", "engines"] and total[-4:] == ["412", "3", "0", "0"]
    assert first[0] == "gpu-0003:18810" and first[-4:] == ["380", "3", "0", "0"]
    assert second[0] == "b300-0001:18814" and second[-4:] == ["32", "0", "0", "0"]
    assert len(first[1]) == len(first[2]) == 30


def test_the_ledger_is_grouped_by_model_when_it_prices_more_than_one() -> None:
    text = render(three_engine_fixture())
    head = next(line for line in text.splitlines() if line.startswith("period"))
    assert "model" in head
    priced = [
        line for line in text.splitlines()
        if line.strip("│ ").startswith(("1 hour", "1 day"))
    ]
    assert len(priced) == 4
    for model in ("deepseek-v4.1-flash", "glm-5.3"):
        assert sum(model in line for line in priced) == 2
    # One model's ledger is the table it always was: no model column.
    single = render(one_engine_fixture())
    single_head = next(
        line for line in single.splitlines() if line.startswith("period")
    )
    assert "model" not in single_head


def test_a_three_engine_render_matches_its_golden() -> None:
    assert render(three_engine_fixture()) == _golden("three_engines")


def test_no_line_exceeds_the_terminal_width_in_a_multi_engine_view() -> None:
    for width in WIDTHS:
        text = lw.render_text(three_engine_fixture(), width=width)
        longest = max(len(line) for line in text.splitlines())
        assert longest <= width, (width, longest)


def test_main_draws_the_bands_of_the_engine_it_names(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--engine`` decides whose three bands are drawn, not only which row is listed.

    The bands hold one engine's figures, so a selection that only labelled the
    table would leave the busiest engine's numbers above another engine's name.
    The whole render is compared, which is what makes the assertion cover the
    bands: they are the only part of it the selection changes.
    """
    document = three_engine_fixture()
    monkeypatch.setattr(lw, "build_document", lambda **_: document)

    assert lw.main(["--engine", B300, "--width", "120"]) == 0
    chosen = capsys.readouterr().out
    assert chosen == lw.render_text(document, engine=B300, width=120)

    assert lw.main(["--width", "120"]) == 0
    default = capsys.readouterr().out
    assert default == lw.render_text(document, width=120)
    # The two differ, so the assertion above is not passing on an unchanged
    # render: with no choice the busiest engine's bands are drawn, and B300 is
    # not it.
    assert chosen != default

    bands = [line for line in chosen.splitlines() if "b300-0001" in line]
    assert bands, chosen
    assert any("glm-5.3" in line for line in bands)


def test_the_queue_band_counts_the_work_lined_up_between_live_and_memory() -> None:
    """Ready work is green from a gate's width; work with dependencies is apart."""
    document = one_engine_fixture()
    width = document["lane"]["router_generation_gate"]["effective_width"]
    document["queue"] = {
        "workers": 15, "ready": int(width), "waiting": 48, "paused": 7,
        "oldest_ready_seconds": 131000.0,
    }
    document["lane"]["worker_slots"] = {"worker_slots": 19}
    lines = render(document).splitlines()
    names = [line.split()[0] for line in lines if line[:1].islower()]
    at = names.index("live")
    assert names[at:at + 3] == ["live", "queue", "memory"]
    row = next(i for i, line in enumerate(lines) if line.startswith("queue"))
    assert lines[row].split()[1:] == [
        "workers", "ready", "paused", "waiting", "slots", "oldest", "ready",
    ]
    assert lines[row + 1].split() == ["15", f"{width:.0f}", "7", "48", "19", "1d"]
    band = _coloured(lw.queue_band(document["queue"], document["lane"]))
    assert "32" in _cell_colour(band, f"{width:.0f}").split(";")
    document["queue"]["ready"] = 1
    thin = _coloured(lw.queue_band(document["queue"], document["lane"]))
    assert "31" in _cell_colour(thin, "1").split(";")


def test_a_document_without_a_queue_draws_no_queue_band() -> None:
    lines = render(one_engine_fixture()).splitlines()
    assert not any(line.startswith("queue") for line in lines)


def test_the_work_queue_counts_local_requests_by_what_they_wait_for(tmp_path) -> None:
    import datetime as dt

    from imas_ambix.agent import work_queue

    pointers = [
        {"phase": "working", "local": True},
        {"phase": "starting", "backend": "omp-local"},
        {"phase": "working", "local": False, "backend": "codex"},
        {
            "phase": "queued", "local": True, "queued_at": "2026-11-15T10:00:00Z",
            "last_admission": {"verdict": "held-for-allowance"},
        },
        {
            "phase": "queued", "local": True, "queued_at": "2026-11-15T11:30:00Z",
            "last_admission": {"verdict": "held-by-gate"},
        },
        {"phase": "queued", "local": True, "queue_hold": {"reason": "lead"}},
        {"phase": "queued", "local": False, "backend": "codex"},
        {"phase": "awaiting-upstream", "local": True},
        {"phase": "held", "local": True},
        {"phase": "complete", "local": True},
    ]
    for at, pointer in enumerate(pointers):
        (tmp_path / f"r-{at}.json").write_text(json.dumps(pointer), encoding="utf-8")
    (tmp_path / "r-torn.json").write_text("{", encoding="utf-8")
    now = dt.datetime(2026, 11, 15, 12, 0, tzinfo=dt.UTC)
    counts = work_queue.read(tmp_path, now)
    assert counts == {
        "workers": 2, "ready": 2, "held_by_admission": 0, "unread": 0,
        "waiting": 1, "paused": 2, "held_projects": {}, "unread_projects": {},
        "admission_reason": None, "oldest_ready_seconds": 7200.0,
    }
    (tmp_path / "r-3.json").unlink()
    assert work_queue.read(tmp_path, now)["oldest_ready_seconds"] == 1800.0
    assert work_queue.read(tmp_path / "absent") is None


# ── the lane's use, split from other load ────────────────────────────


def _split_callers(*, others: bool = True) -> dict[str, Any]:
    """Four project requests in service, and another caller's load beside them.

    The other caller is named everywhere a row could carry a name -- account,
    project, session, host and client -- so a render that leaks any of them is
    caught by searching for the strings rather than by reading the table.
    """
    accounts = [dict(_account_row(VIEWER, 2, 4, 4.0, 0.33), is_project=True)]
    projects = [
        dict(_project_row(VIEWER, "reckon", 2, 4, 4.0), is_project=True)
    ]
    sessions = [
        dict(_session_row(VIEWER, "reckon", "abcd1234", 4, 4.0), is_project=True)
    ]
    other_in_service = 8.0
    other_waiting = 5.0
    bins = _bins([0.0] * 29 + [12.0 if others else 4.0])
    for bin_ in bins["bins"]:
        bin_["project_in_service"] = 4.0 if bin_["in_service"] else 0.0
        bin_["other_in_service"] = 8.0 if bin_["in_service"] else 0.0
    if others:
        accounts.append(
            dict(_account_row("zaccount", 1, 8, other_in_service, 0.67),
                 is_project=False)
        )
        projects.append(
            dict(_project_row("zaccount", "zproject", 1, 8, other_in_service),
                 is_project=False)
        )
        sessions.append(
            dict(_session_row("zaccount", "zproject", "zzzz9999", 8,
                              other_in_service),
                 hosts=["ZOPAQUEHOST"], clients=["zopaqueclient"],
                 is_project=False)
        )
    else:
        other_in_service = other_waiting = 0.0
    return {
        "state": "measured",
        "window_seconds": 300.0,
        "window_start": "2026-10-23T04:35:55Z",
        "window_end": "2026-10-23T04:40:55Z",
        "basis": "finished requests",
        "covered": True,
        "held": 4.0 + other_in_service,
        "project_load": {"in_service": 4.0, "waiting": 0.0, "requests": 4.0},
        "other_load": {
            "in_service": other_in_service,
            "waiting": other_waiting,
            "requests": 13.0 if others else 0.0,
            "longest_wait_s": 300.0 if others else None,
        },
        "accounts": accounts,
        "projects": projects,
        "callers": sessions,
        "history": bins,
        "outcomes": _outcomes(412.0, 3.0, 0.0, 0.0),
    }


def _split_document(*, others: bool = True) -> dict[str, Any]:
    return {
        "lane": _lane(),
        "live": _live(),
        "callers": _split_callers(others=others),
        "ledger": LEDGER,
    }


def test_the_use_bar_reads_a_full_gate_with_both_counts_beside_it() -> None:
    text = lw.render_text(_split_document(), account=VIEWER, width=100)

    assert "100%" in text
    assert "4 this project" in text
    assert "8 other" in text
    assert "░" not in text.split("use")[1].splitlines()[0]


def test_the_other_load_line_counts_running_waiting_and_the_longest_wait() -> None:
    text = lw.render_text(_split_document(), account=VIEWER, width=100)

    line = next(line for line in text.splitlines() if "other load" in line)
    assert "8 running" in line
    assert "5 waiting" in line
    assert "longest wait 5m" in line


def test_no_other_callers_name_host_or_client_reaches_the_render() -> None:
    text = lw.render_text(_split_document(), account=VIEWER, width=100)

    for secret in ("zaccount", "zproject", "zzzz9999", "ZOPAQUEHOST",
                   "zopaqueclient"):
        assert secret not in text


def test_with_no_other_load_the_bar_and_the_line_read_zero_not_nothing() -> None:
    text = lw.render_text(_split_document(others=False), account=VIEWER,
                          width=100)

    assert "33%" in text
    line = next(line for line in text.splitlines() if "other load" in line)
    assert "0 running" in line
    assert "0 waiting" in line


def test_the_split_views_render_whole_at_both_page_widths() -> None:
    for width in (100, 160):
        output = lw.render(_split_document(), account=VIEWER, width=width)
        import io

        from rich.console import Console

        buffer = io.StringIO()
        Console(file=buffer, no_color=True, width=width, highlight=False).print(
            output, soft_wrap=False
        )
        assert all(len(line) <= width for line in buffer.getvalue().splitlines())


# ── the split agreed by the rows, the bar and the strip ──────────────


OWNER_HOST = "10.154.6.12"
OWNER_PORT = 41234
OTHER_HOST = "198.51.100.7"
OTHER_PORT = 42500
OTHER_CLIENT = "zopaqueclient/1.0"


def _spanned_row(now: datetime, host: str, port: int, *,
                 session: str | None = None, run_id: str | None = None,
                 agent: str = "probe/1.0") -> dict:
    """A request in service across the strip's whole half hour."""
    admitted = now - timedelta(seconds=1800)
    return {
        "account": None,
        "project": None,
        "timestamp": admitted.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "deepseek-v4.1-flash",
        "upstream": "http://98dci4-gpu-0003.iter.org:18810",
        "dialect": "anthropic",
        "duration_s": 1800,
        "gate_wait_s": 0.0,
        "caller_hint": f"{host}:{port}|{agent}",
        "run_id": run_id,
        "coordinator_session": session,
        "status": "completed",
        "sample_fraction": 1.0,
    }


def _record_document(tmp_path: Path, *, identity: bool) -> dict[str, Any]:
    """A document whose caller levels come from the publisher's own read.

    Four of this project's requests and eight of another caller's are in
    service across the strip. The project's rows carry no account at all; with
    ``identity`` they carry a run and a session instead, and without it their
    only identity is the owner of the connection they came from.
    """
    now = datetime.now(UTC).replace(microsecond=0)
    if identity:
        rows = [
            _spanned_row(now, OWNER_HOST, 41000, session="sess-mine",
                         run_id=f"run-{index}")
            for index in range(4)
        ]
    else:
        rows = [_spanned_row(now, OWNER_HOST, OWNER_PORT) for _ in range(4)]
    rows += [
        _spanned_row(now, OTHER_HOST, OTHER_PORT, agent=OTHER_CLIENT)
        for _ in range(8)
    ]
    path = tmp_path / "requests.jsonl"
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    page = {
        "state": "measured",
        "refreshed_at": "2026-12-05T07:30:00Z",
        "life_seconds": 180.0,
        "hosts": [{"host": "10.154.6.12", "state": "read", "reason": None,
                   "connections": 1}],
        "connections": [
            {"host": OWNER_HOST, "port": OWNER_PORT, "user": VIEWER}
        ],
    }
    blocks = lane_callers.record_blocks(tmp_path, now=now, owners=page)
    callers = dict(blocks["callers"])
    callers["history"] = blocks["history"]
    callers["outcomes"] = blocks["outcomes"]
    return {"lane": _lane(), "live": _live(), "callers": callers,
            "ledger": LEDGER}


@pytest.mark.parametrize("identity", [False, True])
def test_the_rows_the_bar_and_every_bin_agree_on_the_projects_share(
    tmp_path: Path, identity: bool
) -> None:
    """A caller named by its connection's owner is the project's everywhere."""
    callers = _record_document(tmp_path, identity=identity)["callers"]

    assert callers["project_load"]["in_service"] == pytest.approx(4.0)
    assert callers["other_load"]["in_service"] == pytest.approx(8.0)
    for bin_ in callers["history"]["bins"]:
        assert bin_["project_in_service"] == pytest.approx(4.0)
        assert bin_["other_in_service"] == pytest.approx(8.0)


@pytest.mark.parametrize("identity", [False, True])
def test_the_projects_rows_are_detailed_and_no_other_caller_is(
    tmp_path: Path, identity: bool
) -> None:
    """The rows show the project's work, named or not, and only that."""
    document = _record_document(tmp_path, identity=identity)

    text = lw.render_text(document, account=VIEWER, width=100)
    assert "holds nothing" not in text
    rows = lw._detail_rows(document["callers"], VIEWER, False)
    assert [row["held"] for row in rows] == [pytest.approx(4.0)]


@pytest.mark.parametrize("identity", [False, True])
def test_the_bar_and_the_strip_draw_the_projects_share_in_its_colour(
    tmp_path: Path, identity: bool
) -> None:
    """The bar splits 4 and 8 over a gate twelve wide, and the strip agrees."""
    document = _record_document(tmp_path, identity=identity)
    callers, lane = document["callers"], document["lane"]

    row = lw.use_bar(callers, lane, width=100)[0]
    cells = lw.bar_width(100) * 3
    fill = int(round(cells * 12 / 12))
    mine = int(round(cells * 4 / 12))
    start = row.plain.index("█")
    styles = ["none"] * len(row.plain)
    for span_start, span_end, style in row.spans:
        for index in range(span_start, span_end):
            styles[index] = str(style)
    assert set(styles[start:start + mine]) == {lw.PROJECT_MARK}
    assert set(styles[start + mine:start + fill]) == {lw.OTHER_MARK}
    assert row.plain[start + fill] != "█"

    strip = lw._occupancy_strip(callers["history"]["bins"], 12)
    # Every bin carried another caller's request, so every bin is drawn in the
    # other-load colour -- the same rule the bar applies to the same minutes.
    assert strip.count(f"[{lw.OTHER_MARK}]") == len(callers["history"]["bins"])
    assert lw.PROJECT_MARK not in strip
    # A bin only this project filled is drawn in the project's colour.
    mine_only = lw._occupancy_strip(
        [{"in_service": 4.0, "project_in_service": 4.0, "other_in_service": 0.0}],
        12,
    )
    assert lw.PROJECT_MARK in mine_only and lw.OTHER_MARK not in mine_only


def _publish_owner_map(state_home: Path, now: datetime) -> Path:
    """Publish a measured caller map naming this login's own connection."""
    directory = state_home / "ambix"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "caller-owners.json"
    path.write_text(
        json.dumps({
            "state": "measured",
            "refreshed_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "life_seconds": 180.0,
            "hosts": [{"host": OWNER_HOST, "state": "read", "reason": None,
                       "connections": 1}],
            "connections": [{"host": OWNER_HOST, "port": OWNER_PORT,
                             "user": VIEWER}],
        }),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("identity", [False, True])
def test_the_watch_document_resolves_the_owner_only_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identity: bool
) -> None:
    """The document the watch builds carries the published owner map's split.

    This is the live path the watch and the GPU panel actually render, not the
    private callers document: the owner page is read from the state home the
    caller-refresh command publishes to, so a caller that carries no account
    is the project's in the bar, the rows and every history bin.
    """
    now = datetime.now(UTC).replace(microsecond=0)
    state_home = tmp_path / "state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    _publish_owner_map(state_home, now)
    if identity:
        rows = [
            _spanned_row(now, OWNER_HOST, 41000, session="sess-mine",
                         run_id=f"run-{index}")
            for index in range(4)
        ]
    else:
        rows = [_spanned_row(now, OWNER_HOST, OWNER_PORT) for _ in range(4)]
    rows += [
        _spanned_row(now, OTHER_HOST, OTHER_PORT, agent=OTHER_CLIENT)
        for _ in range(8)
    ]
    (tmp_path / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    lane = tmp_path / "lane.json"
    lane.write_text(
        json.dumps({"observed_at": now.strftime("%Y-%m-%dT%H:%M:%SZ")}),
        encoding="utf-8",
    )

    document = lw.build_document(
        record_dir=tmp_path,
        lane_path=lane,
        endpoints_path=tmp_path / "endpoints.json",
        watch_path=tmp_path / "watch.json",
        queue_dir=tmp_path / "queue",
        now=now,
    )

    callers = document["callers"]
    assert callers["project_load"]["in_service"] == pytest.approx(4.0)
    assert callers["other_load"]["in_service"] == pytest.approx(8.0)
    for bin_ in callers["history"]["bins"]:
        assert bin_["project_in_service"] == pytest.approx(4.0)
        assert bin_["other_in_service"] == pytest.approx(8.0)
    detail = lw._detail_rows(callers, VIEWER, False)
    assert [row["held"] for row in detail] == [pytest.approx(4.0)]
