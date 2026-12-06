"""Node-local watch index placement and verified durable snapshots."""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

from compression import zstd

from imas_ambix.agent.telemetry_index import TelemetryIndex

NETWORK_FILESYSTEM_TYPES = frozenset(
    {
        0x47504653,  # GPFS
        0x6969,  # NFS
        0xFE534D42,  # SMB
        0x0BD00BD0,  # Lustre
    }
)
SNAPSHOT_DIR = Path.home() / ".local" / "state" / "ambix" / "index-snapshots"
SNAPSHOT_PREFIX = "watch-index-"
SNAPSHOT_SUFFIX = ".sqlite3.zst"
SCRATCH_PREFIX = "watch-index-scratch-"
#: Environment override naming the directories, separated by ``os.pathsep``, a
#: snapshot may hold its uncompressed copy in before the index's own directory.
SCRATCH_ROOTS_ENV = "AMBIX_INDEX_SCRATCH"
#: Node-local directories tried before the index's own directory. The index
#: sits in the fleet's small runtime disk, which a second full copy fills; the
#: node's /var is local and far larger.
SCRATCH_ROOTS = (Path("/var/tmp"),)
#: Share of a filesystem that must stay free once a copy has been placed on it.
SCRATCH_RESERVE_FRACTION = 0.10
#: Bound on how much larger a snapshot is once decompressed, used to size the
#: scratch a verification needs when the snapshot carries no digest receipt.
SNAPSHOT_EXPANSION_BOUND = 8
_VERIFIED_SIGNATURES: dict[Path, tuple[int, int, int, int, int]] = {}


def _scratch(parent: Path) -> tempfile.TemporaryDirectory[str]:
    """A scratch directory under *parent*, named for the process that owns it."""
    return tempfile.TemporaryDirectory(
        dir=parent, prefix=f"{SCRATCH_PREFIX}{os.getpid()}-"
    )


def _scratch_roots(beside: Path) -> list[Path]:
    """The directories a copy may go in, in the order they are tried."""
    configured = os.environ.get(SCRATCH_ROOTS_ENV)
    if configured is not None:
        roots = [
            Path(text).expanduser() for text in configured.split(os.pathsep) if text
        ]
    else:
        roots = list(SCRATCH_ROOTS)
    ordered: list[Path] = []
    for root in [*roots, beside]:
        if root not in ordered:
            ordered.append(root)
    return ordered


def scratch_parent(beside: str | Path, needed_bytes: int) -> Path:
    """The first local directory with room for a copy of *needed_bytes*.

    A copy is placed only where the filesystem keeps its reserve free after
    it, so a snapshot never fills the disk the index and its neighbours run
    on. When no directory has room the copy is refused with every reason, and
    the caller reports it rather than writing.
    """
    reasons = []
    for root in _scratch_roots(Path(beside).expanduser()):
        try:
            if not root.is_dir() or not os.access(root, os.W_OK | os.X_OK):
                reasons.append(f"{root}: not a writable directory")
                continue
            if filesystem_type(root) in NETWORK_FILESYSTEM_TYPES:
                reasons.append(f"{root}: network filesystem")
                continue
            usage = shutil.disk_usage(root)
        except OSError as error:
            reasons.append(f"{root}: {error}")
            continue
        reserve = int(usage.total * SCRATCH_RESERVE_FRACTION)
        if usage.free - needed_bytes >= reserve:
            return root
        reasons.append(
            f"{root}: {usage.free} bytes free, {needed_bytes} needed "
            f"and {reserve} kept free"
        )
    raise OSError(
        f"no local disk has room for a {needed_bytes}-byte index copy: "
        + "; ".join(reasons)
    )


def _index_bytes(index_path: Path) -> int:
    """The bytes an online backup of the index can occupy: the file and its WAL."""
    total = 0
    for path in (index_path, index_path.with_name(index_path.name + "-wal")):
        try:
            total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


def _process_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def sweep_scratch(index_path: str | Path) -> list[Path]:
    """Remove scratch directories whose process has gone.

    A snapshot or a restore holds a second copy of the index in scratch while
    it works, and a process that is killed mid-pass never removes it. The index
    lives on a node's local disk, which is small, so a few such copies fill it.
    Each scratch directory carries the pid that made it, and every scratch root
    is node-local, so a pid that no longer runs here owns nothing that is in
    use. A shared root such as /var/tmp may hold other users' directories, so
    only directories this user owns are considered.
    """
    beside = Path(index_path).expanduser().parent
    removed = []
    entries = []
    for root in _scratch_roots(beside):
        try:
            entries.extend(sorted(root.glob(f"{SCRATCH_PREFIX}*")))
        except OSError:
            continue
    uid = os.getuid()
    for entry in entries:
        owner = entry.name[len(SCRATCH_PREFIX) :].split("-", 1)[0]
        if not owner.isdigit() or _process_is_alive(int(owner)):
            continue
        try:
            if entry.stat().st_uid != uid:
                continue
        except OSError:
            continue
        shutil.rmtree(entry, ignore_errors=True)
        if not entry.exists():
            removed.append(entry)
    return removed


def filesystem_type(path: str | Path) -> int:
    """Return Linux statfs f_type for the nearest existing parent of *path*."""
    ancestor = Path(path).expanduser().resolve()
    while not ancestor.exists():
        if ancestor == ancestor.parent:
            raise FileNotFoundError(path)
        ancestor = ancestor.parent
    # f_type is the first native long of struct statfs on Linux.
    buffer = ctypes.create_string_buffer(256)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.statfs(os.fsencode(ancestor), buffer) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(ancestor))
    return ctypes.c_ulong.from_buffer_copy(buffer).value


def require_local(path: str | Path) -> Path:
    """Refuse a network filesystem before SQLite can enable WAL there."""
    target = Path(path).expanduser()
    kind = filesystem_type(target)
    if kind in NETWORK_FILESYSTEM_TYPES:
        raise ValueError(
            f"watch index requires local disk for WAL: {target} (statfs={kind:#x})"
        )
    return target


def resolve_index_path(explicit: str | Path | None = None) -> Path | None:
    """Resolve explicit path, environment override, then fleet local runtime."""
    if explicit:
        return require_local(explicit)
    override = os.environ.get("AMBIX_WATCH_INDEX")
    if override:
        return require_local(override)
    runtime = os.environ.get("FLEET_RUNTIME_DIR")
    if runtime:
        root = Path(runtime).expanduser()
        candidate = root / "ambix" / "watch-index.sqlite3"
        if root.is_dir() and filesystem_type(candidate) not in NETWORK_FILESYSTEM_TYPES:
            return candidate
    return None


def enable_wal(index: TelemetryIndex) -> None:
    """Set WAL on a local writer and verify SQLite accepted it."""
    require_local(index.path)
    mode = index._conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    if mode.lower() != "wal":
        raise RuntimeError(f"SQLite refused WAL at {index.path}: {mode}")


def _snapshot_paths(directory: Path) -> list[Path]:
    return sorted(directory.glob(f"{SNAPSHOT_PREFIX}*{SNAPSHOT_SUFFIX}"), reverse=True)


def snapshot_exists(*, directory: Path | None = None) -> bool:
    """Whether any durable index snapshot is available for restore."""
    return bool(_snapshot_paths(SNAPSHOT_DIR if directory is None else directory))


def read_window_rows(
    index_path: str | Path,
    start: float,
    end: float,
    *,
    directory: Path | None = None,
    timeout: float = 5.0,
) -> list[dict[str, object]]:
    """Records for ``[start, end)``, from the index or a snapshot that reaches it.

    The live index keeps a bounded history, so a period older than the period
    it now holds is no longer answerable from the same store, while every
    snapshot under home is a complete copy of the index as it stood when it was
    taken. A period the live index still covers is answered from it, because
    that is the current store; a period it has shed is answered from the
    newest verified snapshot that still carries a row in the window.
    """
    target = Path(index_path)
    if target.exists():
        try:
            with TelemetryIndex.readonly(target, timeout=timeout) as index:
                rows = index.rows(start, end)
        except sqlite3.DatabaseError:
            rows = []
        if rows:
            return rows
    directory = SNAPSHOT_DIR if directory is None else directory
    for source in _snapshot_paths(directory):
        rows = _snapshot_window_rows(source, start, end, target)
        if rows:
            return rows
    return []


def _snapshot_window_rows(
    source: Path, start: float, end: float, beside: Path
) -> list[dict[str, object]]:
    """Records for ``[start, end)`` from one snapshot, or none when it cannot."""
    if not _snapshot_is_verified(source, beside.parent):
        return []
    needed = source.stat().st_size * SNAPSHOT_EXPANSION_BOUND
    try:
        with _scratch(scratch_parent(beside.parent, needed)) as scratch:
            candidate = Path(scratch) / "snapshot.sqlite3"
            _decompress_and_check(source, candidate)
            with TelemetryIndex.readonly(candidate) as index:
                return index.rows(start, end)
    except (
        OSError,
        ValueError,
        sqlite3.DatabaseError,
        zstd.ZstdError,
    ) as error:
        print(f"snapshot read failed: {source}: {error}", file=sys.stderr, flush=True)
        return []


def _decompress_and_check(source: Path, destination: Path) -> None:
    with zstd.open(source, "rb") as compressed, destination.open("wb") as plain:
        shutil.copyfileobj(compressed, plain, length=1024 * 1024)
    with sqlite3.connect(f"file:{destination}?mode=ro", uri=True) as checked:
        result = checked.execute("PRAGMA quick_check").fetchone()
        if result is None or result[0] != "ok":
            raise ValueError(f"snapshot quick_check failed: {source}: {result}")


def index_requires_rebuild(path: Path) -> bool:
    """Match the measurement schema refusal made by the ingest writer."""
    return TelemetryIndex.requires_rebuild(path)


def install_index(source: Path, target: Path) -> None:
    """Replace a closed index after clearing sidecars from its former inode."""
    require_local(target)
    for suffix in ("-wal", "-shm"):
        target.with_name(target.name + suffix).unlink(missing_ok=True)
    os.replace(source, target)


def _signature(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _digest_path(snapshot: Path) -> Path:
    return snapshot.with_name(f"{snapshot.name}.sha256")


def _stream_digest(snapshot: Path) -> str:
    digest = hashlib.sha256()
    with zstd.open(snapshot, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_is_verified(source: Path, local_dir: Path) -> bool:
    """Verify changed snapshot bytes, reusing only an unchanged prior verdict."""
    try:
        signature = _signature(source)
        if _VERIFIED_SIGNATURES.get(source) == signature:
            return True
        receipt = _digest_path(source)
        if receipt.exists():
            receipt_signature = _signature(receipt)
            expected = receipt.read_text(encoding="ascii").strip()
            if len(expected) != 64 or any(
                c not in "0123456789abcdef" for c in expected
            ):
                raise ValueError(f"invalid snapshot digest receipt: {receipt}")
            if _stream_digest(source) != expected:
                raise ValueError(f"snapshot digest mismatch: {source}")
            if _signature(receipt) != receipt_signature:
                raise ValueError("snapshot digest receipt changed while it was checked")
        else:
            needed = source.stat().st_size * SNAPSHOT_EXPANSION_BOUND
            with _scratch(scratch_parent(local_dir, needed)) as scratch:
                _decompress_and_check(source, Path(scratch) / "check.sqlite3")
        if _signature(source) != signature:
            raise ValueError("snapshot changed while it was checked")
    except (
        OSError,
        UnicodeError,
        ValueError,
        sqlite3.DatabaseError,
        zstd.ZstdError,
    ) as error:
        _VERIFIED_SIGNATURES.pop(source, None)
        print(
            f"snapshot verification failed: {source}: {error}",
            file=sys.stderr,
            flush=True,
        )
        return False
    _VERIFIED_SIGNATURES[source] = signature
    return True


def _verified_snapshots(directory: Path, local_dir: Path) -> list[Path]:
    verified = []
    for source in _snapshot_paths(directory):
        if _snapshot_is_verified(source, local_dir):
            verified.append(source)
    return verified


def snapshot_index(
    index: TelemetryIndex | Path,
    *,
    directory: Path | None = None,
    now: datetime | None = None,
) -> Path:
    """Back up online, compress, verify, then retain three verified copies."""
    index_path = require_local(index.path if hasattr(index, "path") else index)
    directory = SNAPSHOT_DIR if directory is None else directory
    directory.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    final = directory / f"{SNAPSHOT_PREFIX}{stamp}{SNAPSHOT_SUFFIX}"
    parent = scratch_parent(index_path.parent, _index_bytes(index_path))
    with _scratch(parent) as scratch:
        plain = Path(scratch) / "backup.sqlite3"
        with (
            closing(
                sqlite3.connect(index_path.resolve().as_uri() + "?mode=ro", uri=True)
            ) as source,
            closing(sqlite3.connect(plain)) as destination,
        ):
            destination.execute("PRAGMA journal_mode=OFF")
            destination.execute("PRAGMA synchronous=OFF")
            source.backup(destination)
            destination.execute("PRAGMA journal_mode=OFF")
            destination.execute("PRAGMA synchronous=OFF")
            result = destination.execute("PRAGMA quick_check").fetchone()
            if result is None or result[0] != "ok":
                raise ValueError(f"snapshot scratch quick_check failed: {result}")
        staged = directory / f".{final.name}.{os.getpid()}.tmp"
        receipt = _digest_path(final)
        staged_receipt = directory / f".{receipt.name}.{os.getpid()}.tmp"
        try:
            digest = hashlib.sha256()
            with plain.open("rb") as source, zstd.open(staged, "wb") as compressed:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    compressed.write(chunk)
            with staged.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(staged, final)
            signature = _signature(final)
            if _stream_digest(final) != digest.hexdigest():
                raise ValueError(f"snapshot digest mismatch: {final}")
            if _signature(final) != signature:
                raise ValueError("snapshot changed while it was checked")
            with staged_receipt.open("w", encoding="ascii") as stream:
                stream.write(digest.hexdigest() + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(staged_receipt, receipt)
            _VERIFIED_SIGNATURES[final] = signature
        except Exception:
            final.unlink(missing_ok=True)
            receipt.unlink(missing_ok=True)
            raise
        finally:
            staged.unlink(missing_ok=True)
            staged_receipt.unlink(missing_ok=True)
        verified = _verified_snapshots(directory, index_path.parent)
        for old in verified[3:]:
            old.unlink()
            _digest_path(old).unlink(missing_ok=True)
    return final


def restore_index(path: Path, *, directory: Path | None = None) -> Path | None:
    """Restore the newest usable copy, falling back on damage or old schema."""
    target = require_local(path)
    directory = SNAPSHOT_DIR if directory is None else directory
    if target.exists() or not directory.is_dir():
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    for source in _snapshot_paths(directory):
        with _scratch(target.parent) as scratch:
            candidate = Path(scratch) / "restored.sqlite3"
            try:
                _decompress_and_check(source, candidate)
                if index_requires_rebuild(candidate):
                    print(
                        f"snapshot skipped (incompatible schema): {source}",
                        file=sys.stderr,
                        flush=True,
                    )
                    continue
                install_index(candidate, target)
            except (
                OSError,
                ValueError,
                sqlite3.DatabaseError,
                zstd.ZstdError,
            ) as error:
                print(
                    f"snapshot restore failed: {source}: {error}",
                    file=sys.stderr,
                    flush=True,
                )
            else:
                return source
    return None


def snapshot_digest(snapshot: str | Path) -> str:
    """SHA-256 of a snapshot's index bytes, whether compressed or plain."""
    source = Path(snapshot).expanduser()
    if source.suffix == ".zst":
        return _stream_digest(source)
    return hashlib.sha256(source.read_bytes()).hexdigest()


@contextmanager
def open_snapshot_index(
    source: str | Path, *, beside: str | Path
) -> Iterator[Path]:
    """Yield a readable plain index from *source*, unpacking it if compressed.

    A compressed snapshot is unpacked into a scratch directory placed by
    :func:`scratch_parent`, sized from the expansion bound, and checked with the
    same integrity check a restore uses, so a damaged snapshot is refused before
    anything reads it. The scratch copy is removed when the context exits. A
    plain snapshot is yielded unchanged.
    """
    source_path = Path(source).expanduser()
    if source_path.suffix != ".zst":
        yield source_path
        return
    needed = source_path.stat().st_size * SNAPSHOT_EXPANSION_BOUND
    with _scratch(scratch_parent(beside, needed)) as scratch:
        plain = Path(scratch) / "snapshot.sqlite3"
        _decompress_and_check(source_path, plain)
        yield plain


def snapshot_if_due(
    index: TelemetryIndex | Path, *, directory: Path | None = None
) -> Path | None:
    """Take one snapshot per UTC day after an ingest tick has committed."""
    index_path = Path(index.path if hasattr(index, "path") else index)
    directory = SNAPSHOT_DIR if directory is None else directory
    with closing(
        sqlite3.connect(index_path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as source:
        has_samples = source.execute("SELECT 1 FROM sample LIMIT 1").fetchone()
    if has_samples is None:
        return None
    today = datetime.now(UTC).strftime("%Y%m%d")
    for path in _snapshot_paths(directory):
        if path.name.startswith(f"{SNAPSHOT_PREFIX}{today}T") and _snapshot_is_verified(
            path, index_path.parent
        ):
            return None
    return snapshot_index(index_path, directory=directory)


class SnapshotScheduler:
    """Launch at most one snapshot worker while ticks continue on the writer."""

    def __init__(self, index_path: Path, *, directory: Path | None = None) -> None:
        self.index_path = index_path
        self.directory = SNAPSHOT_DIR if directory is None else directory
        self._thread: threading.Thread | None = None

    def schedule(self) -> bool:
        """Queue a snapshot when no prior worker is still running."""
        if self._thread is not None and self._thread.is_alive():
            return False
        self._thread = threading.Thread(target=self._run, name="watch-index-snapshot")
        self._thread.start()
        return True

    def _run(self) -> None:
        try:
            snapshot_if_due(self.index_path, directory=self.directory)
        except Exception as error:
            print(f"snapshot failed: {error}", file=sys.stderr, flush=True)

    def join(self) -> None:
        """Let an in-flight snapshot finish before the ingest process exits."""
        if self._thread is not None:
            self._thread.join()
