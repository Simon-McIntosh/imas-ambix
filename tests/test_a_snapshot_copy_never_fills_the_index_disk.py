"""A snapshot's uncompressed copy goes where there is room, or is refused.

The daily snapshot backs the watch index up into scratch before compressing
it. The scratch was beside the index, on the fleet node's 23 GB runtime disk,
so once the index reached 9 GB a snapshot held a second 9 GB copy on that disk
beside every session's working files. The copy now goes to the first local
directory that keeps a reserve free after it, the node's /var/tmp before the
index's own directory, and a snapshot with nowhere to put its copy is refused
without writing anything.
"""

from __future__ import annotations

import os
import shutil
import sqlite3
from collections import namedtuple
from pathlib import Path

import pytest

from imas_ambix.agent import index_placement

Usage = namedtuple("Usage", "total used free")
GIB = 1024**3


def _disks(monkeypatch: pytest.MonkeyPatch, free: dict[Path, int]) -> None:
    real = shutil.disk_usage

    def usage(path):
        for root, available in free.items():
            if Path(path) == root:
                return Usage(100 * GIB, 100 * GIB - available, available)
        return real(path)

    monkeypatch.setattr(index_placement.shutil, "disk_usage", usage)


def _index(path: Path) -> Path:
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE sample (value INTEGER)")
        connection.executemany(
            "INSERT INTO sample VALUES (?)", [(n,) for n in range(1000)]
        )
    return path


def test_the_copy_goes_to_the_scratch_root_with_room(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beside = tmp_path / "runtime"
    roomy = tmp_path / "var-tmp"
    beside.mkdir()
    roomy.mkdir()
    monkeypatch.setenv(index_placement.SCRATCH_ROOTS_ENV, str(roomy))
    _disks(monkeypatch, {beside: 12 * GIB, roomy: 80 * GIB})

    assert index_placement.scratch_parent(beside, 9 * GIB) == roomy


def test_a_root_without_its_reserve_is_passed_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beside = tmp_path / "runtime"
    tight = tmp_path / "var-tmp"
    beside.mkdir()
    tight.mkdir()
    monkeypatch.setenv(index_placement.SCRATCH_ROOTS_ENV, str(tight))
    # 15 GiB free less a 9 GiB copy leaves 6 GiB, under the 10 GiB reserve.
    _disks(monkeypatch, {tight: 15 * GIB, beside: 50 * GIB})

    assert index_placement.scratch_parent(beside, 9 * GIB) == beside


def test_a_snapshot_with_nowhere_to_copy_is_refused_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beside = tmp_path / "runtime"
    beside.mkdir()
    index = _index(beside / "watch-index.sqlite3")
    snapshots = tmp_path / "snapshots"
    monkeypatch.setenv(index_placement.SCRATCH_ROOTS_ENV, "")
    _disks(monkeypatch, {beside: 12 * GIB - 1})
    monkeypatch.setattr(index_placement, "_index_bytes", lambda _path: 9 * GIB)

    with pytest.raises(OSError, match="no local disk has room") as refused:
        index_placement.snapshot_index(index, directory=snapshots)

    assert str(beside) in str(refused.value)
    assert list(snapshots.iterdir()) == []
    assert not list(beside.glob(f"{index_placement.SCRATCH_PREFIX}*"))


def test_a_snapshot_with_room_still_completes(tmp_path: Path) -> None:
    beside = tmp_path / "runtime"
    beside.mkdir()
    index = _index(beside / "watch-index.sqlite3")
    snapshots = tmp_path / "snapshots"

    final = index_placement.snapshot_index(index, directory=snapshots)

    assert final.is_file()
    assert not list(beside.glob(f"{index_placement.SCRATCH_PREFIX}*"))


def test_the_sweep_reaches_the_scratch_root_and_only_this_users_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    beside = tmp_path / "runtime"
    root = tmp_path / "var-tmp"
    beside.mkdir()
    root.mkdir()
    monkeypatch.setenv(index_placement.SCRATCH_ROOTS_ENV, str(root))
    gone = root / f"{index_placement.SCRATCH_PREFIX}4242-abandoned"
    gone.mkdir()
    monkeypatch.setattr(index_placement, "_process_is_alive", lambda _pid: False)

    other_user = os.getuid() + 1
    monkeypatch.setattr(index_placement.os, "getuid", lambda: other_user)
    assert index_placement.sweep_scratch(beside / "watch-index.sqlite3") == []
    assert gone.is_dir()

    monkeypatch.undo()
    monkeypatch.setenv(index_placement.SCRATCH_ROOTS_ENV, str(root))
    monkeypatch.setattr(index_placement, "_process_is_alive", lambda _pid: False)
    assert index_placement.sweep_scratch(beside / "watch-index.sqlite3") == [gone]
    assert not gone.exists()
