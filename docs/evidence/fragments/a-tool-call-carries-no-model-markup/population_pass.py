"""Run the tool-input markup watch over the baseline window's retained calls.

The walk over clive runs is census.py's, extracted so this pass and the census
share it rather than each writing its own. The matcher and the watch are the
production ones.

The baseline census found twenty leaked calls among 93,565. Most of those runs
are no longer on disk, so this pass reports two populations: the retained calls
it walks, and the twenty leaked arguments preserved as fixtures, which are the
same arguments the census counted. A firing in the retained population is
listed with the text that matched.

Usage:
    python3 population_pass.py [--runs-dir DIR] [--fixtures-dir DIR] \
        [--start ISO] [--end ISO] [--census]

``--census`` prints census.py's own report, from the extracted walk, so the two
outputs can be compared line for line.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Iterator

from imas_ambix.agent.tool_input_markup import TOKEN, ToolInputWatch

PLAN_NODES = ("dsml-markup-leak", "a-tool-call-carries-no-model-markup")
DEFAULT_RUNS_DIR = os.path.expanduser("~/.config/reckon/crew/runs")
DEFAULT_REPORTS_DIR = os.path.expanduser(
    "~/.config/reckon/crew/reports/imas-ambix/a-tool-call-carries-no-model-markup"
)
DEFAULT_START = "2026-10-20T00:00:00Z"
DEFAULT_END = "2026-10-22T19:00:00Z"


def parse(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp.replace("Z", "+00:00"))


def walk_runs(
    start: datetime, end: datetime, runs_dir: str = DEFAULT_RUNS_DIR
) -> Iterator[tuple[str, list[tuple[str, object]]]]:
    """Yield (run, its tool calls) for every clive run in the window.

    A run with no tool calls is still yielded, because the census counts it.
    """
    for name in sorted(os.listdir(runs_dir)):
        run = os.path.join(runs_dir, name)
        try:
            worker = json.load(open(os.path.join(run, "worker.json")))
        except (OSError, ValueError):
            continue
        if worker.get("backend") != "clive" or not worker.get("launched_at"):
            continue
        if not start <= parse(worker["launched_at"]) < end:
            continue
        if any(node in name for node in PLAN_NODES):
            continue
        stream = os.path.join(run, "stream.jsonl")
        if not os.path.isfile(stream):
            continue
        calls: list[tuple[str, object]] = []
        for line in open(stream, errors="replace"):
            if '"tool_use"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            content = (record.get("message") or {}).get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if block.get("type") != "tool_use":
                    continue
                calls.append((str(block.get("name")), block.get("input")))
        yield name, calls


def walk_calls(
    start: datetime, end: datetime, runs_dir: str = DEFAULT_RUNS_DIR
) -> Iterator[tuple[str, str, object]]:
    """Yield (run, tool name, input) for every tool call in the window."""
    for name, calls in walk_runs(start, end, runs_dir):
        for tool, tool_input in calls:
            yield name, tool, tool_input


def census_counts(
    start: datetime, end: datetime, runs_dir: str = DEFAULT_RUNS_DIR
) -> tuple[int, int, list[tuple[str, str]]]:
    """The census figures: runs, calls, and the calls carrying the token."""
    runs = 0
    calls = 0
    leaked: list[tuple[str, str]] = []
    for name, run_calls in walk_runs(start, end, runs_dir):
        runs += 1
        for tool, tool_input in run_calls:
            calls += 1
            if TOKEN in json.dumps(tool_input, ensure_ascii=False):
                leaked.append((name, tool))
    return runs, calls, leaked


def watch_chunks(text: str, width: int = 1) -> str | None:
    """Feed *text* as input_json_delta events and return the matched opening."""
    watch = ToolInputWatch()
    for offset in range(0, len(text), width):
        watch.observe(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": text[offset : offset + width],
                },
            }
        )
    return watch.matched_opening


def render(tool_input: object) -> str:
    return json.dumps(tool_input, ensure_ascii=False)


def leaked_fixtures(fixtures_dir: str, group: str) -> list[tuple[str, str]]:
    index = json.load(open(os.path.join(fixtures_dir, "index.json")))
    found: list[tuple[str, str]] = []
    for entry in index["fixtures"]:
        if entry["group"] != group:
            continue
        fixture = json.load(
            open(os.path.join(fixtures_dir, entry["file"]), encoding="utf-8")
        )
        if fixture.get("delivered_argument") is not None:
            found.append((entry["file"], fixture["delivered_argument"]))
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default=DEFAULT_RUNS_DIR)
    parser.add_argument("--fixtures-dir", default=DEFAULT_REPORTS_DIR + "/fixtures")
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--census", action="store_true")
    args = parser.parse_args()

    start, end = parse(args.start), parse(args.end)
    runs, calls, census_leaked = census_counts(start, end, args.runs_dir)
    print(f"window {start.isoformat()} to {end.isoformat()}")
    print(f"clive runs {runs}; tool calls {calls}; calls carrying {TOKEN!r}: {len(census_leaked)}")
    if args.census:
        from collections import Counter

        print("by tool", dict(Counter(tool for _, tool in census_leaked)))
        print("runs with a leaked call", len({run for run, _ in census_leaked}))
        for run, tool in census_leaked:
            print(f"  {run}  {tool}")
        return 0

    firings: list[tuple[str, str, str]] = []
    for name, tool, tool_input in walk_calls(start, end, args.runs_dir):
        text = render(tool_input)
        opening = watch_chunks(text)
        if opening is not None:
            firings.append((name, tool, opening))
    print(f"retained population: {calls} calls in {runs} runs")
    print(f"retained firings: {len(firings)}")
    for name, tool, opening in firings:
        print(f"  retained  {name}  {tool}  matched {opening!r}")

    fixtures = leaked_fixtures(args.fixtures_dir, "leak")
    fixture_firings = 0
    for name, argument in fixtures:
        for width in (1, 7):
            if watch_chunks(argument, width) is None:
                print(f"  fixture MISSED at width {width}: {name}")
        if watch_chunks(argument, 1) is not None:
            fixture_firings += 1
    print(f"leaked fixture arguments: {len(fixtures)}")
    print(f"fixture firings (one per leaked call): {fixture_firings}")
    outside = [item for item in firings]
    print(f"firings outside the twenty leaked calls: {len(outside)}")
    for name, tool, opening in outside:
        print(f"  outside  {name}  {tool}  matched {opening!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())