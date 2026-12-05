"""CLI commands for managing Ambix agent deployments."""

from __future__ import annotations

import getpass
import os
import re
import secrets
import shlex
import stat
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from imas_ambix.agent.profile import (
    ModelProfile,
    SiteConfig,
    list_profiles,
    load_profile,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import TextIO

    from imas_ambix.agent.bench import BenchReport
    from imas_ambix.agent.profile import SiteServerConfig
    from imas_ambix.agent.router import Upstream
    from imas_ambix.agent.telemetry_ingest import TickReport

console = Console()
stderr_console = Console(stderr=True)

# Engine types that have uv-managed environments
ENGINE_TYPES = ("vllm", "sglang")

_SERVE_COMMENT_PREFIX = "ambix-serve;"
_ROUTER_COMMENT_PREFIX = "ambix-router;"
_SUPPORTED_GPU_COUNTS = frozenset({2, 4, 6, 8})


@dataclass(frozen=True)
class ModelMetadata:
    """Model identity and optional context reported by a live endpoint."""

    model_id: str
    max_context: int | None = None


@dataclass(frozen=True)
class ProbeResult:
    """Sanitized result of probing an OpenAI-compatible models endpoint."""

    readiness: str
    models: tuple[ModelMetadata, ...] = ()


@dataclass(frozen=True)
class LiveRoute:
    """A scheduler candidate qualified by its own models endpoint."""

    model_id: str
    node: str
    port: int
    gpu_count: int
    job_id: str
    base_url: str
    max_context: int | None
    readiness: str
    job_name: str

    @property
    def topology(self) -> str:
        """Human-readable launch topology."""
        return f"{self.gpu_count}×H200" if self.gpu_count else "override"

    @property
    def selector(self) -> str:
        """Canonical route selector, unique across concurrent allocations."""
        return f"{self.model_id}@{self.gpu_count}xh200#{self.job_id}"

    @property
    def label(self) -> str:
        """Credential-free display label."""
        return (
            f"{self.model_id} · {self.topology} · "
            f"{self.node}:{self.port} · job {self.job_id}"
        )


# ── Config resolution ───────────────────────────────────────────────


def _load_dotenv() -> dict[str, str]:
    """Load KEY=VALUE pairs from a ``.env`` file if present.

    Supports comments (``#``), blank lines, optional quoting, and
    does **not** override variables already set in the environment.
    """
    env_path = Path.cwd() / ".env"
    if not env_path.is_file():
        return {}
    values: dict[str, str] = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip("\"'")
        if key and key not in os.environ:
            values[key] = val
            os.environ[key] = val
    return values


CREDENTIAL_KEY_NAME = "AMBIX_AGENT_API_KEY"

# Where group and other may hold no permission at all on a credentials file.
CREDENTIAL_EXPECTED_MODE = 0o600
_CREDENTIAL_FORBIDDEN_BITS = 0o077


def _dotenv_value(path: Path, name: str) -> str | None:
    """Return the value *name* holds in a dotenv-style file, or ``None``."""
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        if key.strip() == name:
            return val.strip().strip("\"'") or None
    return None


def _read_key_file(path: Path) -> str | None:
    """Read ``AMBIX_AGENT_API_KEY`` from a dotenv-style file."""
    return _dotenv_value(path, CREDENTIAL_KEY_NAME)


def _credentials_mode_refusal(path: Path) -> str | None:
    """Return the refusal for a credentials file group or other can reach.

    A credential is only as private as its file mode, so the check names the
    file and the mode in force rather than leaving the operator to run ``ls``.
    """
    mode = path.stat().st_mode & 0o777
    if not mode & _CREDENTIAL_FORBIDDEN_BITS:
        return None
    return (
        f"Credentials preflight failed; {path} is mode {mode:o}, and a "
        "credentials file must not be readable or writable by group or other. "
        f"Set it to {CREDENTIAL_EXPECTED_MODE:o}."
    )


def credentials_preflight(
    site: SiteConfig, *, required: tuple[str, ...] = ()
) -> list[str]:
    """Return the reasons a start must not read *site*'s credentials file.

    A start that will authenticate must be refused before it submits a job,
    because the job runs on a node that cannot see the submitting operator's
    environment: a key missing here would surface there as an engine that comes
    up without the key it was asked to enforce. An absent file is only a
    problem when a key is *required* -- an open endpoint is the serve default,
    and a machine with no key file is a legitimate configuration for it.
    """
    path = site.api_key_file
    if not path.is_file():
        if not required:
            return []
        names = ", ".join(required)
        return [
            f"Credentials preflight failed; {path} does not exist, so the "
            f"required key {names} cannot be read from it."
        ]
    refusal = _credentials_mode_refusal(path)
    if refusal is not None:
        return [refusal]
    return [
        f"Credentials preflight failed; the required key {name} is missing "
        f"from {path} and no other source supplies it."
        for name in required
        if _dotenv_value(path, name) is None
    ]


def _resolve_api_key(cli_value: str | None) -> str | None:
    """Resolve API key: CLI flag > envvar > CWD .env > home credentials file."""
    if cli_value:
        return cli_value
    env_key = os.environ.get("AMBIX_AGENT_API_KEY")
    if env_key:
        return env_key
    _load_dotenv()
    env_key = os.environ.get("AMBIX_AGENT_API_KEY")
    if env_key:
        return env_key
    site = SiteConfig.from_env()
    return _read_key_file(site.api_key_file)


def _serve_required_credentials(auth: bool, api_key: str | None) -> tuple[str, ...]:
    """The credentials-file keys a serve must find in the file to authenticate.

    A key named on the command line or already in the environment means the
    file is not consulted for it, so requiring it there would refuse a launch
    whose key is present by another source. Only the last remaining source is
    required, which is what makes the refusal name a key that truly is absent.
    """
    if not auth or api_key is not None:
        return ()
    if os.environ.get(CREDENTIAL_KEY_NAME):
        return ()
    return (CREDENTIAL_KEY_NAME,)


def _resolve_serve_auth(auth: bool, cli_value: str | None, site) -> str | None:
    """Resolve the key a serve should enforce, or ``None`` for an open port.

    An open endpoint is the default: the cluster is already the authentication
    boundary, and a key readable only inside one storage group would lock the
    standalone consumer launcher out of the endpoint it exists to reach.
    Naming a key implies wanting it enforced, so a value arms auth on its own
    rather than being silently discarded, and asking for auth with no
    resolvable key is a launch error rather than a quiet downgrade to an open
    port -- an operator who asked to be protected must not be handed the
    opposite.
    """
    if not (auth or cli_value):
        return None
    resolved = _resolve_api_key(cli_value)
    if resolved is None:
        raise click.ClickException(
            "--auth was requested but no API key resolved from --api-key, "
            f"AMBIX_AGENT_API_KEY, or {site.api_key_file}."
        )
    return resolved


def _agent_config() -> dict[str, str]:
    """Resolve ``[tool.ambix.agent]`` from nearest pyproject.toml."""
    for parent in [Path.cwd(), *Path.cwd().parents]:
        pyproject = parent / "pyproject.toml"
        if pyproject.is_file():
            import tomllib

            try:
                data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
                return data.get("tool", {}).get("ambix", {}).get("agent", {})
            except Exception:
                return {}
    return {}


def _default_profile() -> str | None:
    """Resolve default profile: envvar > pyproject.toml [tool.ambix.agent]."""
    env_val = os.environ.get("AMBIX_AGENT_DEFAULT_PROFILE")
    if env_val:
        return env_val
    return _agent_config().get("default_profile")


def _default_url() -> str | None:
    """Resolve default URL: envvar > pyproject.toml [tool.ambix.agent]."""
    env_val = os.environ.get("AMBIX_AGENT_URL")
    if env_val:
        return env_val
    return _agent_config().get("url")


def _resolve_slug(slug: str | None) -> str:
    """Return *slug* if given, else fall back to default profile."""
    if slug:
        return slug
    default = _default_profile()
    if default:
        return default
    raise click.ClickException(
        "No profile specified and no default_profile configured.\n"
        "Set [tool.ambix.agent] default_profile in pyproject.toml "
        "or AMBIX_AGENT_DEFAULT_PROFILE envvar."
    )


def _load_profile(slug: str | None):
    resolved = _resolve_slug(slug)
    try:
        return load_profile(resolved)
    except FileNotFoundError as exc:
        raise click.ClickException(str(exc)) from exc


def _scale_profile(profile, gpus: int, server: str | None = None):
    """Return a copy of *profile* with GPU count and dependent resources scaled.

    Adjusts ``engine.tensor_parallel``, ``slurm.gpus`` and ``slurm.memory``.
    Host memory scales because it stages weights, whose footprint follows the
    card count; ``slurm.cpus`` deliberately does NOT, because an engine's cores
    run one API server, one engine core and one worker per rank, and every
    worker spends most of its time blocked on the device. Scaling them off cards
    exhausts a reservation that two groups share and leaves a co-running job
    pending on cores beside idle GPUs. Override a single launch with ``--cpus``.
    The caller's profile is not mutated.

    *server* is the declared server the launch is placed on. A profile may
    describe a topology per server, because the same card count needs a
    different split on a different accelerator generation, so the resolution
    is keyed on both. ``None`` asks about the card count alone.
    """
    # A declared variant for this card count carries its own checkpoint and
    # sizing, so it replaces proportional scaling rather than being scaled.
    variant = profile.for_gpus(gpus, server=server)
    if variant is not profile:
        return variant
    base_gpus = profile.slurm.gpus
    if gpus == base_gpus:
        return profile
    ratio = gpus / base_gpus
    mem_str = profile.slurm.memory
    mem_val = int(mem_str[:-1])
    mem_unit = mem_str[-1]
    new_memory = f"{max(1, round(mem_val * ratio))}{mem_unit}"
    return profile.model_copy(
        deep=True,
        update={
            "slurm": profile.slurm.model_copy(
                update={"gpus": gpus, "memory": new_memory}
            ),
            # --gpus names CARDS, and the cards are tensor_parallel *
            # data_parallel. Assigning the card count straight to
            # tensor_parallel silently multiplied the request by the replica
            # count, so a `--gpus 4` on a two-replica profile asked for eight.
            # Divide instead, and refuse a count the replicas do not divide
            # rather than rounding to something nobody asked for.
            "engine": profile.engine.model_copy(
                update={"tensor_parallel": _tensor_width(profile, gpus)}
            ),
        },
    )


def _tensor_width(profile: ModelProfile, gpus: int) -> int:
    """Tensor width for a card count, given the profile's replica count."""
    replicas = profile.engine.data_parallel
    if replicas > 1 and gpus % replicas:
        raise click.BadParameter(
            f"--gpus {gpus} is not divisible by the profile's "
            f"data_parallel={replicas}; cards are tensor_parallel * "
            f"data_parallel, so choose a multiple of {replicas}."
        )
    return max(1, gpus // replicas)


def _without_speculation(profile: ModelProfile) -> ModelProfile:
    """Return *profile* with every speculation setting cleared.

    The two engine families carry speculation in different keys — vLLM's
    ``speculative_method`` family and SGLang's ``speculative_algorithm`` with
    its DSpark block size. Clearing one family leaves the other's flag in a
    generated serve script, so a launch asked for as "no speculation" would
    still draft.
    """
    return profile.model_copy(
        update={
            "engine": profile.engine.model_copy(
                update={
                    "speculative_method": None,
                    "speculative_num_tokens": None,
                    "speculative_model": None,
                    "speculative_draft_sample_method": None,
                    "speculative_algorithm": None,
                    "speculative_dspark_block_size": None,
                }
            )
        }
    )


def _override_dspark_block_size(profile: ModelProfile, size: int) -> ModelProfile:
    """Return *profile* with its DSpark draft block size overridden.

    Refused unless the profile declares DSpark on an SGLang engine: the block
    size is a DSpark setting, so overriding the profile's declared value is only
    meaningful where DSpark is what runs. Applied elsewhere it emits an engine
    flag with no algorithm to accept it, the engine ignores it, and a sweep cell
    would report the profile's depth while labelled with the one that was asked
    for.
    """
    algorithm = (profile.engine.speculative_algorithm or "").upper()
    if profile.engine.type != "sglang" or algorithm != "DSPARK":
        raise click.ClickException(
            f"--dspark-block-size needs a profile serving DSpark on SGLang; "
            f"{profile.slug!r} runs the {profile.engine.type!r} engine with "
            f"speculative algorithm {profile.engine.speculative_algorithm!r}."
        )
    return profile.model_copy(
        update={
            "engine": profile.engine.model_copy(
                update={"speculative_dspark_block_size": size}
            )
        }
    )


def _concurrency_levels(text: str) -> list[int]:
    """Parse a comma-separated concurrency ladder from ``--levels``.

    Every entry must be a positive integer, and a malformed one refuses the
    whole ladder rather than being dropped: a ladder that silently loses a
    level produces a sweep with a hole in it, which reads as a concurrency the
    sweep decided against rather than as one it never measured. A blank entry
    is malformed for that same reason, so ``4,,8`` is refused rather than
    read as ``4,8``.
    """
    levels: list[int] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise click.BadParameter(
                f"empty component in ladder {text!r}; give levels as 4,8,12,16"
            )
        try:
            value = int(part)
        except ValueError as exc:
            raise click.BadParameter(
                f"{part!r} is not an integer; give levels as 4,8,12,16"
            ) from exc
        if value < 1:
            raise click.BadParameter(f"concurrency level {value} is below 1")
        levels.append(value)
    return levels


@click.group()
def agent() -> None:
    """Manage LLM agent deployments on SLURM GPU clusters."""


@agent.command(name="list")
def list_command() -> None:
    """List available model profiles, marking any that are serving."""
    site = SiteConfig.from_env()
    serving = _serving_slugs(site)

    console.print("[bold]imas-ambix profiles[/]")
    table = Table(box=None, pad_edge=False)
    table.add_column("SLUG", style="cyan", no_wrap=True)
    table.add_column("MODEL", style="bold")
    table.add_column("ENGINE")
    table.add_column("SIZE", justify="right")
    table.add_column("STATUS")

    for slug in list_profiles():
        profile = _load_profile(slug)
        status_cell = "[green]serving[/]" if slug in serving else ""
        table.add_row(
            profile.slug,
            profile.model.name,
            _ENGINE_LABELS.get(profile.engine.type, profile.engine.type),
            f"{profile.model.size_gb} GB",
            status_cell,
        )

    console.print(table)


@agent.command()
@click.argument("slug", required=False, default=None)
def info(slug: str | None) -> None:
    """Show detailed information for a model profile."""
    profile = _load_profile(slug)
    site = SiteConfig.from_env()

    table = Table.grid(padding=(0, 2))
    table.add_column(style="cyan", no_wrap=True)
    table.add_column()
    table.add_row("Model name", profile.model.name)
    table.add_row("HF repo", profile.model.hf_repo)
    table.add_row("Served name", profile.model.served_name)
    table.add_row(
        "Engine", _ENGINE_LABELS.get(profile.engine.type, profile.engine.type)
    )
    table.add_row("Tensor parallel", str(profile.engine.tensor_parallel))
    table.add_row("Attention backend", profile.engine.attention_backend)
    table.add_row("Max context", f"{profile.model.max_context:,}")
    table.add_row("Model size", f"{profile.model.size_gb} GB")
    table.add_row(
        "SLURM",
        f"{profile.slurm.gpus}×H200 · {profile.slurm.cpus} CPU "
        f"· {profile.slurm.memory} · serve {profile.slurm.time_serve}",
    )
    table.add_row("Model directory", str(site.model_dir(profile)))
    table.add_row("Cache directory", str(site.cache_dir(profile)))
    if profile.engine.ktransformers is not None:
        table.add_row(
            "KTransformers",
            "\n".join(
                f"{key}: {value}"
                for key, value in profile.engine.ktransformers.model_dump().items()
            ),
        )
    parsers = {
        key: value
        for key, value in profile.engine.parsers.model_dump().items()
        if value is not None
    }
    if parsers:
        table.add_row(
            "Parsers",
            "\n".join(f"{key}: {value}" for key, value in parsers.items()),
        )
    console.print(
        Panel(
            table,
            title=f"[bold]{profile.slug}[/] → {profile.model.served_name}",
            title_align="left",
            border_style="blue",
            padding=(0, 1),
        )
    )


@agent.command()
@click.argument("slug", required=False, default=None)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the SLURM script instead of submitting it.",
)
@click.option(
    "--cpus",
    type=int,
    default=4,
    show_default=True,
    help="Cores to request, and concurrent shard transfers to run.",
)
@click.option(
    "--time",
    "time_limit",
    default=None,
    help=(
        "Wall-clock limit, overriding the profile. Required below the "
        "profile default on a debug partition, which caps at one hour and "
        "pends a larger request forever. Transfers resume, so a truncated "
        "download continues where it stopped."
    ),
)
def download(
    slug: str | None,
    dry_run: bool,
    cpus: int,
    time_limit: str | None,
) -> None:
    """Generate and submit a model download job."""
    from imas_ambix.agent.slurm import generate_download_script, submit_script

    profile = _load_profile(slug)
    site = SiteConfig.from_env()
    script = generate_download_script(profile, site, cpus=cpus, time_limit=time_limit)

    if dry_run:
        console.print(script, markup=False, highlight=False, soft_wrap=True)
        return

    try:
        job_id = submit_script(script)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    console.print(f"Submitted download job {job_id} for {profile.slug}.")


@agent.command()
@click.argument("slug", required=False, default=None)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the SLURM script instead of submitting it.",
)
@click.option(
    "--port",
    type=click.IntRange(1, 65535),
    default=None,
    help="Port to expose on the compute node.",
)
@click.option(
    "--api-key",
    "api_key",
    default=None,
    help="API key for authenticating client requests (also AMBIX_AGENT_API_KEY).",
)
@click.option(
    "--auth",
    "auth",
    is_flag=True,
    help="Require an API key on /v1/* requests, resolved from --api-key, "
    "AMBIX_AGENT_API_KEY, or the home credentials file. The default is open "
    "endpoint: the cluster is already the authentication boundary, and a key "
    "readable only inside one storage group would lock consumers out of it.",
)
@click.option(
    "--server",
    "server",
    default=None,
    help="Name of the declared server to place this serve on. A site that "
    "declares no servers has one, named by its configured GPU host.",
)
@click.option(
    "--gpus",
    type=int,
    default=None,
    help="Override number of GPUs (and tensor-parallel size). "
    "Scales memory proportionally from the profile default. Host cores do "
    "not scale with cards; use --cpus to override them.",
)
@click.option(
    "--cpus",
    type=click.IntRange(1, 64),
    default=None,
    help="Override host cores, applied after any --gpus scaling. This node "
    "carries two overlapping 30-core reservations, so cores are the scarce "
    "resource a serve competes for: an inference server spends most of its "
    "time blocked on the device, and the proportional default reserves cores "
    "a co-running job could use. Probe with `srun --test-only` before "
    "committing to a value.",
)
@click.option(
    "--time",
    "time_limit",
    default=None,
    help="SLURM walltime for this serve, e.g. 3:00:00. Declaring far more than "
    "the work needs makes the scheduler plan the node as occupied for that "
    "long, so short jobs from other users pend behind it. Set it for a "
    "measurement run; the profile default suits a persistent service.",
)
@click.option(
    "--no-speculative",
    is_flag=True,
    help="Serve without speculative decoding. Drafting only pays for itself "
    "when acceptance is high and the batch is large enough to amortise the "
    "draft pass; below that it costs decode rate, so measure both ways.",
)
@click.option(
    "--dspark-block-size",
    "dspark_block_size",
    type=click.IntRange(min=1),
    default=None,
    help="Override the DSpark draft block size — the tokens drafted per step — "
    "for this launch. Each depth is a launch setting rather than a request "
    "parameter, so a sweep across depths cycles the serve once per value "
    "instead of editing the profile.",
)
def serve(
    slug: str | None,
    dry_run: bool,
    port: int | None,
    api_key: str | None,
    auth: bool,
    server: str | None,
    gpus: int | None,
    cpus: int | None,
    no_speculative: bool,
    dspark_block_size: int | None,
    time_limit: str | None,
) -> None:
    """Generate and submit a model serving job."""
    from imas_ambix.agent.slurm import generate_serve_script, submit_script

    profile = _load_profile(slug)
    # Placement is resolved before the card count narrows the profile, because
    # a profile may describe a topology per server: the same card count needs a
    # different split on a different accelerator generation.
    site = SiteConfig.from_env()
    try:
        placement = site.resolve_server(server)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    if gpus is not None:
        try:
            profile = _scale_profile(profile, gpus, server=placement.name)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    if cpus is not None:
        profile = profile.model_copy(
            update={"slurm": profile.slurm.model_copy(update={"cpus": cpus})}
        )
    if time_limit:
        profile = profile.model_copy(
            update={
                "slurm": profile.slurm.model_copy(update={"time_serve": time_limit})
            }
        )
    if no_speculative and dspark_block_size is not None:
        raise click.ClickException(
            "--no-speculative disables drafting, so it cannot be combined with "
            "--dspark-block-size; pass one of the two."
        )
    if dspark_block_size is not None:
        profile = _override_dspark_block_size(profile, dspark_block_size)
    if no_speculative:
        profile = _without_speculation(profile)
    resolved_port = (
        port
        if port is not None
        else profile.slurm.port
        if profile.slurm.port is not None
        else site.default_port
    )
    resolved_key = _resolve_serve_auth(auth, api_key, site)
    script = generate_serve_script(
        profile,
        site,
        port=resolved_port,
        api_key=resolved_key,
        server=placement,
    )

    if dry_run:
        if resolved_key:
            script = script.replace(resolved_key, "****")
        console.print(script, markup=False, highlight=False, soft_wrap=True)
        return

    _require_engine_environment(
        profile,
        site,
        required_credentials=_serve_required_credentials(auth, api_key),
    )

    holder = _running_ambix_job_on_port(site, resolved_port)
    if holder is not None:
        raise click.ClickException(
            f"Port {resolved_port} is already held by running Ambix job "
            f"{holder['name']} (job {holder['jobid']})."
        )

    _refuse_when_partition_cannot_host(placement.partition, cancelling=False)

    try:
        job_id = submit_script(script)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    key_note = " (API key enabled)" if resolved_key else " (NO AUTH — open endpoint)"
    gpu_note = (
        f" ({profile.slurm.gpus}×GPU, {profile.slurm.cpus} CPU)"
        if gpus is not None or cpus is not None
        else ""
    )
    message = (
        f"Submitted serve job {job_id} for {profile.slug}{gpu_note} "
        f"on port {resolved_port}{key_note}."
    )
    console.print(message)
    _republish_endpoint_document(site)


def _refuse_when_partition_cannot_host(partition: str, *, cancelling: bool) -> None:
    """Stop a replacement whose partition has no node able to start it.

    A cancel is only safe while the replacement has somewhere to run. Where no
    node is schedulable the command refuses and names each node with its
    scheduler reason, rather than taking the running serve down and leaving the
    lane with no engine until an administrator resumes a node.
    """
    from imas_ambix.agent.slurm import partition_replacement_refusal

    refusal = partition_replacement_refusal(partition)
    if refusal is None:
        return
    if cancelling:
        raise click.ClickException(
            f"Refusing to cancel the running serve, because {refusal}. "
            "The lane would be left with no engine; resume a node first."
        )
    raise click.ClickException(
        f"Refusing to submit a serve that could not start, because {refusal}. "
        "Resume a node first."
    )


def _job_node(job: dict[str, str]) -> str | None:
    """Return a trustworthy compute-node host for a running allocation."""
    node = job.get("node", "")
    return node if node and "(" not in node else None


def _current_registry_records(site: SiteConfig) -> tuple:
    """Every valid serve registration, without asking the scheduler about liveness.

    ``status`` needs to know which running serves the registry already names;
    reconciling a record against its job is the caller's business, so this reads
    the records as written. A registry that is missing or unreadable is an empty
    tuple rather than an error: "no record" is exactly what the caller reports.
    """
    from imas_ambix.agent.registry import read_registrations

    try:
        return read_registrations(
            site.serve_registry_dir, job_is_running=lambda _job_id: True
        ).current
    except OSError:
        return ()


@agent.command()
@click.option("--reveal", is_flag=True, help="Show the full API key in plaintext.")
def status(reveal: bool) -> None:
    """Show active Ambix agent jobs and how to connect to running models.

    Prints a compact job table, then a connection detail block for each
    RUNNING serve job: served model name, the client URL, a live
    ``/v1/models`` readiness probe, the API key, and the engine/model facts.

    Login and standard compute nodes route directly to the GPU node's serve
    port, so the URL is ``http://<gpu-node>:<port>`` and the probe is
    reliable from there. (SSH port-forwarding to the compute node is
    administratively prohibited, so there is no tunnel.)

    Each endpoint is probed unauthenticated to establish whether it enforces
    a key, because an open endpoint is the serve default and the shared key
    file existing says nothing about what a given port requires. Where a key
    IS enforced it is read from the mode-600 credentials file under the
    operator's home; if you lack read permission it shows ``(no access)`` —
    the filesystem is the gate.
    """
    site = SiteConfig.from_env()
    jobs = _running_jobs(site)

    if not jobs:
        console.print("No imas-ambix agent jobs found.")
        if not _current_registry_records(site):
            console.print(
                "No serve registry either; when a serve is running, "
                "run [bold]imas-ambix agent registry-rebuild[/] to rebuild it."
            )
        _print_endpoint_document_warnings(site, ())
        return

    try:
        key = _read_key_file(site.api_key_file)
        key_display = (
            (key if reveal else _mask_key(key)) if key else "(none configured)"
        )
    except PermissionError:
        key = None
        key_display = "(no access — not key owner)"

    routes, rejected = _discover_live_routes(site, key, jobs=jobs)
    router_jobs = [
        job for job in jobs if _router_port(job.get("comment", "")) is not None
    ]
    live_job_ids = {route.job_id for route in routes}
    registry_records = _current_registry_records(site)
    registered_job_ids = {record.job_id for record in registry_records}
    serve_jobs = [
        job
        for job in jobs
        if job.get("state") == "RUNNING"
        and _serve_port(job.get("comment", "")) is not None
    ]
    missing_registry = [
        job["jobid"] for job in serve_jobs if job["jobid"] not in registered_job_ids
    ]
    represented_job_ids = (
        live_job_ids | registered_job_ids | {job["jobid"] for job in router_jobs}
    )
    pending = [job for job in jobs if job["jobid"] not in represented_job_ids]

    # -- Header line -------------------------------------------------------
    summary = f"{len(routes)} serving"
    if router_jobs:
        summary += f" · {len(router_jobs)} router"
    if pending:
        summary += f" · {len(pending)} other"
    console.print(
        f"[bold]imas-ambix agents[/]  ·  {site.partition}    [dim]{summary}[/]"
    )

    # -- Preferred consumer origin ----------------------------------------
    for job in router_jobs:
        port = _router_port(job.get("comment", ""))
        node = _job_node(job)
        base_url = f"http://{node}:{port}" if node is not None else "(not allocated)"
        probe = (
            _probe_endpoint(base_url, None)
            if job["state"] == "RUNNING" and node is not None
            else ProbeResult("not running")
        )
        releases = (
            ", ".join(sorted({model.model_id for model in probe.models}))
            if probe.models
            else f"({probe.readiness})"
        )

        body = Table.grid(padding=(0, 2))
        body.add_column(style="cyan", no_wrap=True)
        body.add_column()
        body.add_row("URL", base_url)
        body.add_row("Releases", releases)
        body.add_row("State", job["state"])

        ready = probe.readiness == "ready"
        console.print()
        console.print(
            Panel(
                body,
                title=(
                    f"[bold]Preferred consumer origin[/] · {job['name']}   "
                    f"[green]{job['state']}[/] {_fmt_uptime(job['time'])} "
                    f"· job {job['jobid']}"
                ),
                title_align="left",
                subtitle=f"[{('green' if ready else 'yellow')}]"
                f"{probe.readiness.upper()}[/]",
                subtitle_align="right",
                border_style="green" if ready else "yellow",
                padding=(0, 1),
            )
        )

    # -- One boxed panel per probe-qualified route -------------------------
    jobs_by_id = {job["jobid"]: job for job in jobs}
    for route in routes:
        job = jobs_by_id[route.job_id]
        try:
            profile = load_profile(route.job_name)
            # Resolve to the card count this allocation actually holds. The
            # base profile carries its own default sizing, so reporting it
            # unresolved shows a tensor-parallel width and memory budget the
            # running engine never used.
            if route.gpu_count:
                profile = _scale_profile(profile, route.gpu_count)
            facts = _engine_facts(profile)
        except FileNotFoundError:
            facts = ""
        compute = f"{route.node} · {route.topology}"

        requires_key = _endpoint_requires_key(route.base_url)
        if requires_key is False:
            route_key_display = "(none — open endpoint)"
        elif requires_key is None:
            route_key_display = f"{key_display} [dim](unverified)[/]"
        else:
            route_key_display = key_display

        body = Table.grid(padding=(0, 2))
        body.add_column(style="cyan", no_wrap=True)
        body.add_column()
        body.add_row("URL", route.base_url)
        body.add_row("Key", route_key_display)
        if facts:
            body.add_row("Engine", facts)
        body.add_row("Compute", compute)
        if route.max_context is not None:
            body.add_row("Reported context", _fmt_context(route.max_context))
        body.add_row("Selector", route.selector)

        title = (
            f"[bold]{route.job_name}[/] → {route.model_id}   "
            f"[green]RUNNING[/] {_fmt_uptime(job['time'])} · job {job['jobid']}"
        )
        console.print()
        console.print(
            Panel(
                body,
                title=title,
                title_align="left",
                subtitle="[green]READY[/]",
                subtitle_align="right",
                border_style="green",
                padding=(0, 1),
            )
        )

    if rejected:
        console.print()
        console.print("[dim]rejected serve candidates[/]")
        for reason in rejected:
            console.print(f"  [yellow]{reason}[/]")

    # -- Serves the registry names but the live probe did not reach ---------
    registered_by_id = {record.job_id: record for record in registry_records}
    for job in serve_jobs:
        if job["jobid"] in live_job_ids or job["jobid"] not in registered_by_id:
            continue
        record = registered_by_id[job["jobid"]]
        probe = _probe_endpoint(record.origin, None)
        body = Table.grid(padding=(0, 2))
        body.add_column(style="cyan", no_wrap=True)
        body.add_column()
        body.add_row("URL", record.origin)
        body.add_row("Model", record.model_id)
        body.add_row("Job", record.job_id)
        body.add_row("Readiness", probe.readiness)
        console.print()
        console.print(
            Panel(
                body,
                title=f"[bold]registered serve[/] · {record.model_id}",
                title_align="left",
                subtitle=f"[yellow]{probe.readiness.upper()}[/]",
                subtitle_align="right",
                border_style="yellow",
                padding=(0, 1),
            )
        )

    if missing_registry:
        console.print()
        console.print(
            "[red]serve job(s) running with no registry record:[/] "
            + ", ".join(missing_registry)
        )
        console.print(
            "Run [bold]imas-ambix agent registry-rebuild[/] to rebuild the "
            + "registry from the scheduler."
        )

    # -- Pending / non-serve jobs (download, setup, queued) ----------------
    if pending:
        ptable = Table.grid(padding=(0, 2))
        ptable.add_column(style="cyan", no_wrap=True)
        ptable.add_column(style="bold")
        ptable.add_column()
        ptable.add_column()
        for job in pending:
            ptable.add_row(
                job["jobid"],
                job["name"],
                f"[yellow]{job['state']}[/]",
                job["node"],
            )
        console.print()
        console.print("[dim]other jobs[/]")
        console.print(ptable)

    _print_endpoint_document_warnings(site, routes)
    if missing_registry:
        raise SystemExit(1)


def _same_node(first: str, second: str) -> bool:
    """Return whether two spellings name the same scheduler node.

    The scheduler reports the short ``98dci4-gpu-0003`` while a serve
    registration records the fully-qualified ``98dci4-gpu-0003.iter.org``;
    accept both orders of one being a suffix of the other.
    """
    return (
        first == second or first.endswith("." + second) or second.endswith("." + first)
    )


def _endpoint_document_warnings(
    site: SiteConfig, routes: Sequence[LiveRoute]
) -> tuple[str, ...]:
    """Describe how the published endpoint document disagrees with live serves."""
    from imas_ambix.agent.registry import PublishedEndpoint, read_endpoint_document

    path = site.endpoint_document
    if not path.is_file():
        return ()
    try:
        published = read_endpoint_document(path)
    except ValueError as error:
        return (
            f"the published endpoint document at {path} is unreadable "
            f"({error}), so launchers cannot discover any release",
        )

    live_by_model: dict[str, list[LiveRoute]] = {}
    for route in routes:
        live_by_model.setdefault(route.model_id, []).append(route)
    published_by_model: dict[str, list[PublishedEndpoint]] = {}
    for endpoint in published:
        published_by_model.setdefault(endpoint.model_id, []).append(endpoint)

    warnings: list[str] = []
    for model_id, entries in published_by_model.items():
        for entry in entries:
            serving = [
                route
                for route in live_by_model.get(model_id, ())
                if route.port == entry.port
                and route.gpu_count == entry.accelerator_count
                and _same_node(route.node, entry.host)
            ]
            if serving:
                continue
            if live_by_model.get(model_id):
                locations = ", ".join(
                    f"{route.node}:{route.port} ({route.gpu_count}×GPU)"
                    for route in live_by_model[model_id]
                )
                warnings.append(
                    f"the published document names {model_id} at "
                    f"{entry.host}:{entry.port} ({entry.accelerator_count}×GPU), "
                    f"but the live serve is at {locations}"
                )
            else:
                warnings.append(
                    f"the published document names {model_id} at "
                    f"{entry.host}:{entry.port} ({entry.accelerator_count}×GPU), "
                    f"but no running serve is publishing it"
                )
    for model_id, routes_for_model in live_by_model.items():
        published_entries = published_by_model.get(model_id, ())
        for route in routes_for_model:
            published_at = [
                entry
                for entry in published_entries
                if entry.port == route.port
                and entry.accelerator_count == route.gpu_count
                and _same_node(entry.host, route.node)
            ]
            if not published_at:
                warnings.append(
                    f"live serve {model_id} at {route.node}:{route.port} "
                    f"({route.gpu_count}×GPU) is absent from the published "
                    f"endpoint document"
                )
    return tuple(warnings)


def _print_endpoint_document_warnings(
    site: SiteConfig, routes: Sequence[LiveRoute]
) -> None:
    """Print a visible warning when the published document diverges from live."""
    warnings = _endpoint_document_warnings(site, routes)
    if not warnings:
        return
    console.print()
    console.print(
        Panel(
            "\n".join(f"[yellow]• {warning}[/]" for warning in warnings),
            title="[yellow]Published endpoint document disagrees with live serves[/]",
            border_style="yellow",
            padding=(0, 1),
        )
    )


def _resolve_log_job(selector: str | None, site: SiteConfig) -> dict[str, str]:
    """Resolve a job id directly or a profile slug to its newest serve job."""
    if selector is not None and re.fullmatch(r"\d+(?:_\d+)?", selector):
        jobs = _running_jobs(site, job_ids=(selector,))
        match = next((job for job in jobs if job["jobid"] == selector), None)
        if match is None:
            raise click.ClickException(f"No such Ambix job: {selector}.")
        return match

    slug = _resolve_slug(selector)
    matches = [
        job
        for job in _running_jobs(site)
        if job["name"] == slug and _serve_port(job.get("comment", "")) is not None
    ]
    if not matches:
        raise click.ClickException(
            f"No such Ambix job: no active serve for profile {slug!r}."
        )
    return max(matches, key=lambda job: int(job["jobid"].split("_", maxsplit=1)[0]))


def _job_stdout_path(job_id: str) -> Path | None:
    """Read a job's resolved standard-output path from scheduler metadata."""
    result = subprocess.run(
        ["scontrol", "show", "job", "-o", job_id],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise click.ClickException(
            result.stderr.strip() or f"Could not read metadata for Ambix job {job_id}."
        )
    for field in shlex.split(result.stdout):
        key, separator, value = field.partition("=")
        if key == "StdOut" and separator:
            if not value or value in {"(null)", "None", "/dev/null"}:
                return None
            return Path(value)
    return None


def _print_job_log(
    job: dict[str, str], path: Path, *, lines: int, follow: bool
) -> None:
    """Print the end of *path* and optionally continue as it grows."""
    try:
        stream = path.open("r", encoding="utf-8", errors="replace")
    except FileNotFoundError as exc:
        if job["state"] == "PENDING":
            raise click.ClickException(
                f"Ambix job {job['jobid']} exists but has not produced a log yet "
                f"at {path}."
            ) from exc
        raise click.ClickException(
            f"Ambix job {job['jobid']}'s recorded log is no longer readable: {path}."
        ) from exc
    except OSError as exc:
        raise click.ClickException(
            f"Ambix job {job['jobid']}'s recorded log is no longer readable: "
            f"{path} ({exc})."
        ) from exc

    with stream:
        empty = os.fstat(stream.fileno()).st_size == 0
        if lines:
            selected = deque(stream, maxlen=lines)
        else:
            stream.seek(0, os.SEEK_END)
            selected = ()
        if not follow and empty:
            raise click.ClickException(
                f"Ambix job {job['jobid']} exists but has not produced a log yet "
                f"at {path}."
            )

        click.echo(f"Log: {path}")
        for line in selected:
            click.echo(line, nl=False)

        if not follow:
            return

        import time

        try:
            while True:
                chunk = stream.read()
                if chunk:
                    click.echo(chunk, nl=False)
                else:
                    time.sleep(0.5)
        except KeyboardInterrupt:
            return


@agent.command()
@click.argument("selector", required=False, default=None)
@click.option(
    "--follow",
    "-f",
    is_flag=True,
    help="Keep showing output as the log grows.",
)
@click.option(
    "--lines",
    "-n",
    type=click.IntRange(0),
    default=100,
    show_default=True,
    help="Number of trailing lines to show before returning or following.",
)
def logs(selector: str | None, follow: bool, lines: int) -> None:
    """Show an Ambix job log by profile slug or scheduler job id."""
    site = SiteConfig.from_env()
    job = _resolve_log_job(selector, site)
    path = _job_stdout_path(job["jobid"])
    if path is None:
        raise click.ClickException(
            f"Ambix job {job['jobid']} exists but has not produced a log yet."
        )
    _print_job_log(job, path, lines=lines, follow=follow)


# How long a signalled serve is given to leave the queue on its own. Slurm's
# UnkillableStepTimeout is 60 s, and a serve that has to be killed outright can
# outlast it, which drains the node. The wait is bounded well past the engine's
# own teardown so a clean stop never needs the plain cancel.
STOP_SIGNAL_WAIT_SECONDS = 60.0


def _queued_job_states(job_ids: Sequence[str]) -> dict[str, str]:
    """Map each of ``job_ids`` still in the queue to its scheduler state.

    Queried over the user's whole queue rather than ``squeue -j <id>``: a
    finished id can make ``-j`` exit non-zero; a completed job is simply absent
    from the listing, so a missing id means it has left the queue. A query
    failure raises instead of reading as a disappearance.
    """
    user = os.environ.get("USER") or getpass.getuser()
    result = subprocess.run(
        ["squeue", "-h", "-u", user, "-o", "%i|%T"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise click.ClickException(result.stderr.strip() or "Failed to query squeue")
    wanted = set(job_ids)
    states: dict[str, str] = {}
    for line in result.stdout.splitlines():
        job_id, _, state = line.partition("|")
        job_id = job_id.strip()
        if job_id in wanted:
            states[job_id] = state.strip()
    return states


def _scancel(argv: list[str]) -> None:
    result = subprocess.run(argv, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise click.ClickException(result.stderr.strip() or "scancel failed")


def _stop_serve_jobs(
    job_ids: Sequence[str],
    *,
    force: bool = False,
    wait_seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    states: Callable[[Sequence[str]], dict[str, str]] = _queued_job_states,
) -> list[str]:
    """Stop serve jobs by signalling the engine, then waiting for the queue to clear.

    A plain ``scancel`` kills the batch step, and an engine tearing down device
    memory can outlast ``UnkillableStepTimeout``; the node then drains, and on a
    single-node partition the partition has no engine until an administrator
    resumes it. ``--signal=TERM`` reaches the serve script's own TERM trap,
    which closes the engine inside the job, so the job leaves the queue on its
    own. The wait is bounded and reported. The plain cancel is available only
    through ``force``, because it is the form that can drain the node.

    A job that is not RUNNING has no engine to signal and no device memory to
    tear down, so cancelling it outright cannot drain the node; signalling it
    would leave it queued until it started. Those ids are plain cancelled, and
    only the running ones are signalled and waited for.

    Returns the ids still queued when the bounded wait expired, so a caller
    can refuse to claim a stop that did not happen.
    """
    ids = list(dict.fromkeys(job_ids))
    if not ids:
        return []
    wait = STOP_SIGNAL_WAIT_SECONDS if wait_seconds is None else wait_seconds
    if force:
        _scancel(["scancel", *ids])
        return []
    present = states(ids)
    running = [job for job in ids if present.get(job) == "RUNNING"]
    not_running = [job for job in ids if job in present and present[job] != "RUNNING"]
    if not_running:
        _scancel(["scancel", *not_running])
    if not running:
        return []
    _scancel(["scancel", "--signal=TERM", *running])
    console.print(
        f"Signalled TERM to {len(running)} job(s); waiting up to "
        f"{wait:.0f}s for them to leave the queue.",
        markup=False,
    )
    deadline = clock() + wait
    while True:
        still_present = states(running)
        remaining = [job for job in running if job in still_present]
        if not remaining:
            console.print(f"All {len(running)} job(s) left the queue.", markup=False)
            return []
        left = deadline - clock()
        if left <= 0:
            console.print(
                f"{len(remaining)} job(s) still queued after "
                f"{wait:.0f}s: {', '.join(sorted(remaining))}. "
                "Use --force to cancel outright; that can drain the node.",
                markup=False,
            )
            return sorted(remaining)
        sleep(min(2.0, left))


@agent.command()
@click.argument("slug", required=False, default=None)
@click.option("--all", "cancel_all", is_flag=True, help="Cancel ALL ambix jobs.")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
@click.option(
    "--force",
    is_flag=True,
    help="Cancel outright without signalling the engine first. This is the "
    "form that can outlast UnkillableStepTimeout and drain the node, so it is "
    "opt-in.",
)
def shutdown(slug: str | None, cancel_all: bool, yes: bool, force: bool) -> None:
    """Cancel active Ambix agent SLURM jobs.

    Without arguments, cancels serve jobs for the default profile.
    With SLUG, cancels serve jobs for that profile.
    With --all, cancels all ambix jobs (serve, download, setup).

    Each serve is stopped by signalling TERM to its engine inside the job and
    waiting for the job to leave the queue, so the stop cannot drain the node.
    """
    from imas_ambix.agent.profile import SiteConfig

    site = SiteConfig.from_env()
    if cancel_all:
        user = os.environ.get("USER") or getpass.getuser()
        result = subprocess.run(
            ["squeue", "-h", "-u", user, "-A", site.account, "-o", "%i|%j"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise click.ClickException(
                result.stderr.strip() or "Failed to query squeue"
            )
        jobs = [
            tuple(part.strip() for part in line.split("|", 1))
            for line in result.stdout.splitlines()
            if "|" in line
        ]
    else:
        resolved = _resolve_slug(slug) if slug else _default_profile()
        if resolved:
            jobs = [
                (job["jobid"], job["name"]) for job in _profile_jobs(site, resolved)
            ]
        else:
            known = set(list_profiles())
            jobs = [
                (job["jobid"], job["name"])
                for job in _running_jobs(site)
                if job["name"] in known
            ]

    if not jobs:
        console.print("No imas-ambix agent jobs found.")
        return

    if not cancel_all:
        duplicates = [
            name
            for name in {name for _, name in jobs}
            if sum(job_name == name for _, job_name in jobs) > 1
        ]
        if duplicates:
            ids = ", ".join(job_id for job_id, name in jobs if name in duplicates)
            raise click.ClickException(
                f"overlap restart in progress; multiple live jobs: {ids}. "
                "Use --all to cancel all jobs deliberately."
            )

    targets = jobs

    # Show what will be cancelled
    console.print("[bold]Jobs to cancel:[/]")
    for job_id, job_name in targets:
        console.print(f"  {job_id}  {job_name}")

    if not yes and not click.confirm("Proceed?"):
        console.print("Aborted.")
        return

    # Stop jobs by signalling the engine inside the job and waiting for it to
    # leave the queue; a plain cancel is opt-in because it can drain the node.
    job_ids = [jid for jid, _ in targets]
    still_queued = _stop_serve_jobs(job_ids, force=force)
    if still_queued:
        raise click.ClickException(
            f"not stopped: {', '.join(still_queued)} still queued after "
            f"{STOP_SIGNAL_WAIT_SECONDS:.0f}s; re-run with --force to cancel "
            "outright (this can drain the node)"
        )
    console.print(f"[green]Stopped {len(job_ids)} job(s).[/]")
    _remove_cancelled_registrations(site, job_ids)
    _republish_endpoint_document(site, released_jobs=job_ids)


# -- Published endpoint document ---------------------------------------------


def _republish_endpoint_document(
    site: SiteConfig, released_jobs: Sequence[str] = ()
) -> Path | None:
    """Rebuild the public endpoint document from the shared serve registry.

    Reads every serve registration, retains only endpoints that answer an
    anonymous catalog probe, qualifies router origins that cover the released
    models, and atomically rewrites the document. A publish that finds no
    registration while a serve is running keeps the document it would have
    erased and reports why. Best-effort: a registry or scheduler fault cannot
    undo a serve that has already been submitted or cancelled, so the fault is
    reported as a warning and the command completes.
    """
    from imas_ambix.agent.registry import (
        _fetch_anonymous_catalog,
        discover_routing_origins,
        publish_registrations,
    )

    try:
        jobs = _running_jobs(site)
        result = publish_registrations(
            site.serve_registry_dir,
            site.endpoint_document,
            running_jobs=[job["jobid"] for job in jobs],
            fetch_catalog=_fetch_anonymous_catalog,
            servers=site.declared_servers,
            routing_origins_for=lambda endpoints: discover_routing_origins(
                endpoints, jobs
            ),
            released_jobs=released_jobs,
            # Every record is kept here and the origin probe decides: a serve
            # submitted a moment ago may not be listed yet, and dropping its
            # record would publish a document that omits it.
            keep_unlisted_records=True,
        )
    except (OSError, ValueError, click.ClickException) as error:
        console.print(
            f"[yellow]warning: could not republish the endpoint document: {error}[/]"
        )
        return None
    if result.reason is not None:
        console.print(f"[yellow]warning: {result.reason}[/]")
    return result.path


@agent.command(name="registry-rebuild")
@click.option(
    "--directory",
    type=click.Path(file_okay=False),
    default=None,
    help="Registry directory to write; defaults to the operator state home.",
)
def registry_rebuild(directory: str | None) -> None:
    """Rebuild the serve registry from the scheduler's record of running serves.

    Each running serve job is turned into the record its own launch wrote, from
    the job id, node, GPU count and comment port the scheduler holds together
    with the committed profile. This is the recovery path for a registry lost
    with a reclaimed tree: the serves were never restarted, so the scheduler
    still knows everything a record needs, and a second run changes nothing. A
    dated copy of the rebuilt state is written beside the registry.
    """
    from imas_ambix.agent.registry import rebuild_registrations

    site = SiteConfig.from_env()
    jobs = _running_jobs(site)
    result = rebuild_registrations(
        jobs,
        directory or site.serve_registry_dir,
        servers=site.declared_servers,
    )
    for path in result.written:
        console.print(f"[green]wrote[/] {path}")
    for path in result.unchanged:
        console.print(f"[dim]unchanged[/] {path}")
    if not result.written and not result.unchanged:
        console.print(
            "No running serve jobs found; nothing to rebuild. Start a serve, "
            "or pass --directory to rebuild another registry."
        )
    if result.skipped:
        console.print(
            "[yellow]skipped[/] serve job(s) with no rebuildable profile: "
            + ", ".join(result.skipped)
        )
    if result.snapshot is not None:
        console.print(f"dated copy: {result.snapshot}")


def _remove_cancelled_registrations(site: SiteConfig, job_ids: Sequence[str]) -> None:
    """Delete the shared registration records of the cancelled serve jobs.

    A cancelled job's own EXIT trap removes its record when it runs, but a
    hard kill or node drain can skip the trap; removing the record here too
    (idempotently) guarantees the next republish drops the release.
    """
    from imas_ambix.agent.registry import remove_registration

    directory = site.serve_registry_dir
    for job_id in job_ids:
        remove_registration(job_id, directory)


# -- Key management ----------------------------------------------------------


def _mask_key(key: str) -> str:
    """Return a masked representation of an API key."""
    if len(key) <= 8:
        return key[:2] + "***"
    return key[:4] + "..." + key[-4:]


def _running_jobs(
    site: SiteConfig,
    *,
    job_ids: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    """Return Ambix SLURM jobs as a list of field dicts.

    Each entry has ``jobid``, ``name`` (the profile slug), ``state``,
    ``time``, ``node`` (or the pending reason), allocated ``gres``, and the
    scheduler ``comment``. The remaining wall clock is read when the row
    carries it; a row without it still identifies an allocation and simply
    leaves the lifetime unknown. With explicit ids the query reconciles shared
    registrations independent of their owner; otherwise it retains the
    operator-scoped status view. Query failure is distinct from an empty queue.
    """
    selector = (
        ["-j", ",".join(job_ids)]
        if job_ids
        else [
            "-u",
            os.environ.get("USER") or getpass.getuser(),
        ]
    )
    result = subprocess.run(
        [
            "squeue",
            "-h",
            *selector,
            "-A",
            site.account,
            "-o",
            "%i|%j|%T|%M|%R|%b|%k|%L",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise click.ClickException(result.stderr.strip() or "Failed to query squeue")
    jobs: list[dict[str, str]] = []
    for line in result.stdout.strip().splitlines():
        parts = line.split("|")
        if len(parts) not in (7, 8):
            continue
        entry = {
            "jobid": parts[0].strip(),
            "name": parts[1].strip(),
            "state": parts[2].strip(),
            "time": parts[3].strip(),
            "node": parts[4].strip(),
            "gres": parts[5].strip(),
            "comment": parts[6].strip(),
        }
        if len(parts) == 8:
            entry["timeleft"] = parts[7].strip()
        jobs.append(entry)
    return jobs


def _profile_jobs(site: SiteConfig, slug: str) -> list[dict[str, str]]:
    """Select active scheduler jobs for one serving profile."""
    return [
        job
        for job in _running_jobs(site)
        if job["name"] == slug and job["state"] in {"RUNNING", "PENDING"}
    ]


def _placement_of_running_serve(
    site: SiteConfig, job_id: str | None
) -> SiteServerConfig | None:
    """The declared server a running serve sits on, or ``None`` when unknown.

    A replacement serve belongs where the serve it replaces was. Resolving the
    placement from the site instead would answer a different question -- the
    server the site lists first -- and move a serve running on the second
    server onto the first, or refuse to start at all once the first server's
    reservation is not the one the job was admitted under.

    The registration is where a serve's placement is recorded, and it carries
    every spelling of it: the server name when the serve was placed on a
    declared server, and the host the job ran on, with or without the cluster
    component. Resolving those belongs to the registry, which already resolves
    them for the document's servers array, so this reads the registration and
    asks it -- a second comparison here would answer differently the moment the
    spellings reached it in a form it did not anticipate.
    """
    if job_id is None or not site.servers:
        return None
    from imas_ambix.agent.registry import (
        read_registrations,
        server_for_registration,
    )

    records = read_registrations(
        site.serve_registry_dir,
        job_is_running=lambda _job_id: True,
    ).current
    record = next((item for item in records if item.job_id == job_id), None)
    if record is None:
        return None
    return server_for_registration(record, site.servers)


def _serving_slugs(site: SiteConfig) -> set[str]:
    """Profile slugs whose running allocation passed its endpoint probe."""
    known = set(list_profiles())
    routes, _ = _discover_live_routes(site, _read_key_file(site.api_key_file))
    return {route.job_name for route in routes if route.job_name in known}


def _endpoint_requires_key(url: str, timeout: float = 4.0) -> bool | None:
    """Whether ``{url}/v1/models`` rejects an unauthenticated request.

    The serve default is an open endpoint, so the credentials file existing says
    nothing about what a given endpoint enforces. Reporting the file's key
    beside an open port tells an operator the opposite of the truth, and the
    endpoint can answer the question directly. ``None`` means the probe itself
    was inconclusive.
    """
    import urllib.error
    import urllib.request

    request = urllib.request.Request(f"{url.rstrip('/')}/v1/models")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status != 200
    except urllib.error.HTTPError as error:
        return error.code in {401, 403}
    except OSError:
        return None


def _probe_endpoint(url: str, api_key: str | None, timeout: float = 4.0) -> ProbeResult:
    """Probe ``{url}/v1/models`` and return validated, sanitized metadata."""
    import json as json_module
    import urllib.error
    import urllib.request

    req = urllib.request.Request(f"{url.rstrip('/')}/v1/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return ProbeResult(f"http {resp.status}")
            try:
                payload = json_module.load(resp)
            except (
                json_module.JSONDecodeError,
                UnicodeDecodeError,
                TypeError,
            ):
                return ProbeResult("malformed response")
            raw_models = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(raw_models, list) or not raw_models:
                return ProbeResult("empty models")
            models: list[ModelMetadata] = []
            for item in raw_models:
                if not isinstance(item, dict):
                    continue
                model_id = item.get("id")
                if not isinstance(model_id, str) or not model_id.strip():
                    continue
                if any(ord(character) < 32 for character in model_id):
                    continue
                context = item.get("max_model_len", item.get("max_context_length"))
                if not isinstance(context, int) or isinstance(context, bool):
                    context = None
                models.append(ModelMetadata(model_id.strip(), context))
            if not models:
                return ProbeResult("empty models")
            return ProbeResult("ready", tuple(models))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return ProbeResult("auth-fail")
        return ProbeResult(f"http {exc.code}")
    except (
        urllib.error.URLError,
        TimeoutError,
        OSError,
    ):
        return ProbeResult("unreachable")


def _comment_port(comment: str, prefix: str) -> int | None:
    """Extract a validated port from a recognized scheduler comment."""
    if not comment.startswith(prefix):
        return None
    fields = dict(
        field.split("=", 1)
        for field in comment[len(prefix) :].split(";")
        if "=" in field
    )
    try:
        port = int(fields.get("port", ""))
    except ValueError:
        return None
    return port if 1 <= port <= 65535 else None


def _serve_port(comment: str) -> int | None:
    """Extract a serve port from an Ambix scheduler comment."""
    return _comment_port(comment, _SERVE_COMMENT_PREFIX)


def _router_port(comment: str) -> int | None:
    """Extract a router port from an Ambix scheduler comment."""
    return _comment_port(comment, _ROUTER_COMMENT_PREFIX)


def _require_engine_environment(
    profile: ModelProfile,
    site: SiteConfig,
    *,
    required_credentials: tuple[str, ...] = (),
) -> None:
    """Refuse to submit a serve whose engine environment or credentials fail.

    Called at submit rather than at render, so ``--dry-run`` still prints a
    script on a machine that has neither. *required_credentials* names the keys
    the launch will ask the engine to enforce; an empty tuple means the launch
    is an open endpoint and needs no key.
    """
    from imas_ambix.agent.slurm import engine_environment_problems

    problems = engine_environment_problems(profile, site)
    problems += credentials_preflight(site, required=required_credentials)
    if problems:
        raise click.ClickException("\n".join(problems))


def _running_ambix_job_on_port(site: SiteConfig, port: int) -> dict[str, str] | None:
    """Return the running Ambix job that owns *port*, if one exists."""
    for job in _running_jobs(site):
        if job.get("state") != "RUNNING":
            continue
        comment = job.get("comment", "")
        if port in {_serve_port(comment), _router_port(comment)}:
            return job
    return None


def _batch_script_port(job_id: str) -> int | None:
    """Recover one concrete serve port from scheduler-owned batch metadata."""
    result = subprocess.run(
        ["scontrol", "write", "batch_script", job_id, "-"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None
    pattern = re.compile(
        r"^\s*PORT=(?:['\"]?(\d+)['\"]?|\$\{AMBIX_PORT:-(\d+)\})\s*$",
        re.MULTILINE,
    )
    ports = {
        int(value)
        for match in pattern.finditer(result.stdout)
        for value in match.groups()
        if value is not None and 1 <= int(value) <= 65535
    }
    return ports.pop() if len(ports) == 1 else None


def _allocated_gpus(gres: str) -> int | None:
    """Extract the GPU count from SLURM's allocated generic resources.

    The scheduler spells the same allocation several ways, and the resource
    name is not always the first token: ``squeue %b`` reports the TRES form
    ``gres/gpu:2`` and the typed form ``gres/gpu:h200:1``, while a plain
    ``gpu:2`` and the ``gres/gpu=2`` of a TRES list also occur. Anchoring on
    the bare name alone silently reads every prefixed form as no allocation,
    which presents a healthy endpoint as an unsupported one.
    """
    match = re.search(r"(?:^|,)(?:gres/)?gpu(?::[^,:=]+)?[:=](\d+)(?:\(|,|$)", gres)
    return int(match.group(1)) if match else None


def _discover_live_routes(
    site: SiteConfig,
    api_key: str | None,
    *,
    jobs: list[dict[str, str]] | None = None,
) -> tuple[list[LiveRoute], list[str]]:
    """Probe scheduler candidates and return only route-local ready models."""
    candidates = _running_jobs(site) if jobs is None else jobs
    routes: list[LiveRoute] = []
    rejected: list[str] = []
    known_profiles = set(list_profiles())
    for job in candidates:
        if job.get("state") != "RUNNING":
            continue
        comment = job.get("comment", "")
        job_name = job.get("name", "")
        if comment.startswith(_SERVE_COMMENT_PREFIX):
            port = _serve_port(comment)
        elif job_name in known_profiles:
            port = _batch_script_port(job.get("jobid", ""))
        else:
            continue
        job_id = job.get("jobid", "?")
        node = _job_node(job)
        gpu_count = _allocated_gpus(job.get("gres", ""))
        if node is None:
            rejected.append(f"job {job_id}: no allocated compute node")
            continue
        if port is None:
            rejected.append(f"job {job_id}: no trustworthy serve port")
            continue
        if gpu_count not in _SUPPORTED_GPU_COUNTS:
            rejected.append(f"job {job_id}: unsupported or missing GPU allocation")
            continue
        base_url = f"http://{node}:{port}"
        probe = _probe_endpoint(base_url, api_key)
        if probe.readiness != "ready":
            rejected.append(f"job {job_id}: {probe.readiness}")
            continue
        for model in probe.models:
            routes.append(
                LiveRoute(
                    model_id=model.model_id,
                    node=node,
                    port=port,
                    gpu_count=gpu_count,
                    job_id=job_id,
                    base_url=base_url,
                    max_context=model.max_context,
                    readiness=probe.readiness,
                    job_name=job_name,
                )
            )
    routes.sort(key=lambda route: (route.model_id, route.gpu_count, route.job_id))
    return routes, rejected


def _router_auth_header(api_key: str | None) -> tuple[str, str] | None:
    return ("Authorization", f"Bearer {api_key}") if api_key else None


def _resolve_router_upstreams(site: SiteConfig, api_key: str | None) -> list[Upstream]:
    """Prefer probe-qualified registrations, then add scheduler-only routes."""
    from imas_ambix.agent.registry import read_registrations
    from imas_ambix.agent.router import Upstream

    directory = site.serve_registry_dir
    records = read_registrations(directory, job_is_running=lambda _job_id: True).current
    running_ids: set[str] | None = None
    if records:
        try:
            jobs = _running_jobs(
                site, job_ids=tuple(record.job_id for record in records)
            )
        except click.ClickException:
            # A scheduler outage must not erase still-probeable shared records.
            running_ids = None
        else:
            running_ids = {
                job["jobid"] for job in jobs if job.get("state") == "RUNNING"
            }

    auth_header = _router_auth_header(api_key)
    upstreams: list[Upstream] = []
    seen_origins: set[str] = set()
    registered_job_ids: set[str] = set()
    held_job_ids = {record.job_id for record in records if record.held}
    for record in records:
        if record.held:
            continue
        if running_ids is not None and record.job_id not in running_ids:
            continue
        probe = _probe_endpoint(record.origin, None)
        if probe.readiness != "ready" or record.model_id not in {
            model.model_id for model in probe.models
        }:
            continue
        upstreams.append(
            Upstream(
                base_url=record.origin,
                auth_header=auth_header,
                model_id=record.model_id,
                # Width from the record the serve wrote, so ranking does not
                # depend on the engine echoing it back through its catalog.
                accelerator_count=record.accelerator_count,
            )
        )
        seen_origins.add(record.origin.rstrip("/"))
        registered_job_ids.add(record.job_id)

    try:
        scheduler_routes, _ = _discover_live_routes(site, api_key)
    except click.ClickException:
        if upstreams:
            return upstreams
        raise
    for route in scheduler_routes:
        if route.job_id in held_job_ids:
            continue
        normalized_origin = route.base_url.rstrip("/")
        if route.job_id in registered_job_ids or normalized_origin in seen_origins:
            continue
        upstreams.append(
            Upstream(
                base_url=route.base_url,
                auth_header=auth_header,
                model_id=route.model_id,
            )
        )
        seen_origins.add(normalized_origin)
    return upstreams


@agent.command(name="router")
@click.option("--host", default="0.0.0.0", show_default=True)
@click.option("--port", type=click.IntRange(1, 65535), required=True)
@click.option(
    "--api-key",
    default=None,
    help="Optional key forwarded to authenticated upstream engines.",
)
@click.option(
    "--submit",
    is_flag=True,
    help="Submit the router as a standing CPU-only SLURM service.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the standing-service SLURM script without submitting it.",
)
@click.option(
    "--cpus",
    type=click.IntRange(1, 64),
    default=None,
    help=(
        "Host cores for a submitted router allocation. Defaults to the site's "
        "router entry."
    ),
)
@click.option(
    "--memory",
    default=None,
    help=(
        "Host memory for a submitted router allocation. Defaults to the site's "
        "router entry."
    ),
)
@click.option(
    "--any-node",
    is_flag=True,
    help=(
        "Submit even when the router would not start on the host and port "
        "consumers dial."
    ),
)
@click.option(
    "--prefix-probe",
    is_flag=True,
    help="Log where each caller's prompt stops matching its previous turn.",
)
@click.option(
    "--gate-file",
    type=click.Path(),
    default=None,
    help=(
        "Gate control file to read. The resolver takes the first source that "
        "names one: this option, then AMBIX_ROUTER_GATE_PATH, then the site "
        "control path (SiteConfig.gate_control_path, default "
        "<base_dir>/agents/control/router-gate.json), then the lane document's sibling."
    ),
)
def router_command(
    host: str,
    port: int,
    api_key: str | None,
    submit: bool,
    dry_run: bool,
    cpus: int | None,
    memory: str | None,
    any_node: bool,
    prefix_probe: bool,
    gate_file: str | None,
) -> None:
    """Run or submit the multi-engine pass-through router."""
    from imas_ambix.agent.router import DynamicUpstreamResolver, serve_router

    site = SiteConfig.from_env()
    # Resolve the gate control file once, here, so the path a submitted job
    # carries is absolute and independent of the submitting shell's working
    # directory and of any ``~`` the shell would not expand under sbatch. The
    # value a reader audits from the job is then the file in force.
    gate_path = Path(gate_file).expanduser().resolve() if gate_file else None
    if submit or dry_run:
        from imas_ambix.agent.slurm import (
            generate_router_script,
            router_address_gap,
            submit_script,
        )

        if api_key is not None:
            raise click.ClickException(
                "--api-key cannot be embedded in a submitted router script; "
                "use keyless upstreams or run the router in the foreground."
            )
        try:
            script = generate_router_script(
                site,
                port=port,
                cpus=cpus,
                memory=memory,
                prefix_probe=prefix_probe,
                gate_file=gate_path,
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        gap = router_address_gap(site, port)
        if dry_run:
            console.print(script, markup=False, highlight=False, soft_wrap=True)
            if gap:
                click.echo(f"Not submittable as placed: {gap}.", err=True)
            return
        if gap and not any_node:
            raise click.ClickException(
                f"{gap}. Pass --any-node to submit it where it is placed."
            )
        try:
            job_id = submit_script(script)
        except RuntimeError as exc:
            raise click.ClickException(str(exc)) from exc
        console.print(
            f"Submitted keyless router job {job_id} on port {port} "
            f"({cpus or site.router.cpus} CPU, {memory or site.router.memory}, "
            f"partition {site.router.partition}"
            + (f", node {site.router.node}" if site.router.node else "")
            + ")."
        )
        return

    resolved_key = _resolve_api_key(api_key) if api_key else None
    resolver = DynamicUpstreamResolver(
        lambda: _resolve_router_upstreams(site, resolved_key)
    )

    serve_router(
        resolver,
        host=host,
        port=port,
        lane_document=Path(site.endpoint_document).with_name("lane.json"),
        gate_file=gate_path,
    )


def _resolve_live_route(
    routes: list[LiveRoute],
    selector: str | None,
    *,
    interactive: bool,
) -> LiveRoute:
    """Resolve a live route without silently choosing among ambiguous matches."""
    matches = routes
    if selector:
        folded = selector.casefold()
        matches = [
            route
            for route in routes
            if selector in {route.selector, route.job_id}
            or folded
            in {
                route.model_id.casefold(),
                f"{route.model_id}@{route.gpu_count}xh200".casefold(),
            }
        ]
    if not matches:
        detail = f" matching {selector!r}" if selector else ""
        raise click.ClickException(f"No ready local model route{detail}.")
    if len(matches) == 1:
        return matches[0]
    if not interactive:
        choices = ", ".join(route.selector for route in matches)
        raise click.ClickException(f"Ambiguous live route; choose one of: {choices}")
    for index, route in enumerate(matches, start=1):
        click.echo(f"  {index}) {route.label}", err=True)
    choice = click.prompt(
        "Select local route", type=click.IntRange(1, len(matches)), err=True
    )
    return matches[choice - 1]


def _explicit_live_route(
    url: str,
    model_id: str | None,
    api_key: str | None,
) -> LiveRoute:
    """Probe and validate an explicitly supplied local endpoint."""
    base_url = url.rstrip("/")
    if not base_url or any(ord(character) < 32 for character in base_url):
        raise click.ClickException("Explicit local endpoint URL is invalid.")
    probe = _probe_endpoint(base_url, api_key)
    if probe.readiness != "ready":
        raise click.ClickException(
            f"Explicit local endpoint is not ready: {probe.readiness}."
        )
    models = {model.model_id: model for model in probe.models}
    if model_id is not None and model_id not in models:
        raise click.ClickException(
            f"Model {model_id!r} is not reported by the explicit local endpoint."
        )
    if model_id is None and len(models) != 1:
        choices = ", ".join(sorted(models))
        raise click.ClickException(
            f"Explicit local endpoint reports several models; select one of: {choices}"
        )
    selected_id = model_id or next(iter(models))
    selected = models[selected_id]
    return LiveRoute(
        model_id=selected.model_id,
        node="explicit",
        port=0,
        gpu_count=0,
        job_id="explicit",
        base_url=base_url,
        max_context=selected.max_context,
        readiness=probe.readiness,
        job_name="explicit",
    )


# Display names for engine types (TOML stores the lowercase launcher key).
_ENGINE_LABELS = {"vllm": "vLLM", "sglang": "SGLang", "ktransformers": "KTransformers"}


def _fmt_uptime(slurm_time: str) -> str:
    """Render squeue ``%M`` (``[DD-]HH:MM:SS`` or ``MM:SS``) compactly.

    ``33:10`` → ``33m``, ``1:02:03`` → ``1h02m``, ``2-03:04:05`` → ``2d03h``.
    Falls back to the raw value on any unexpected shape.
    """
    raw = slurm_time.strip()
    days, _, hms = raw.partition("-")
    if not hms:
        hms, days = days, ""
    parts = hms.split(":")
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return raw
    if days:
        return f"{int(days)}d{nums[0]:02d}h"
    if len(nums) == 3:
        return f"{nums[0]}h{nums[1]:02d}m"
    if len(nums) == 2:
        return f"{nums[0]}m"
    return raw


def _fmt_context(n: int) -> str:
    """Human-readable context length, e.g. 1048576 → ``1.0M``."""
    if n >= 1_000_000:
        return f"{n / 1_048_576:.1f}M"
    if n >= 1_000:
        return f"{n // 1024}K"
    return str(n)


def _engine_facts(profile) -> str:
    """One-line engine/model summary for the status detail block.

    Example: ``vLLM · TP=8 · ctx 1.0M · fp8 KV · MTP×5 · 640G``.
    """
    e = profile.engine
    engine_label = _ENGINE_LABELS.get(e.type, e.type)
    # Served context = max_total_tokens when set (the real cap), else the
    # model's theoretical max_context.
    served_ctx = e.max_total_tokens or profile.model.max_context
    # Replicas are named alongside the tensor width because the CARD COUNT is
    # their product: a bare "TP=2" on a four-card serve reads as two cards,
    # which is the same trap as a field whose name invites a different question
    # than the one it answers.
    width = f"TP={e.tensor_parallel}"
    if e.data_parallel > 1:
        width = f"{width}×DP={e.data_parallel}"
    parts = [
        engine_label,
        width,
        f"ctx {_fmt_context(served_ctx)}",
    ]
    if e.kv_cache_dtype:
        parts.append(f"{e.kv_cache_dtype} KV")
    if e.speculative_method:
        spec = e.speculative_method.upper()
        if e.speculative_num_tokens:
            spec += f"×{e.speculative_num_tokens}"
        parts.append(spec)
    parts.append(profile.slurm.memory)
    return " · ".join(parts)


def _update_dotenv_key(
    path: Path,
    key: str,
    value: str,
    *,
    header: str | None = None,
    mode: int = 0o600,
) -> None:
    """Set *key*=*value* in a dotenv file, preserving other lines.

    If the key exists, its line is replaced in-place.  If not, the
    key=value pair is appended.  Write is atomic (tmp + rename).
    """
    lines: list[str] = []
    replaced = False

    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                k, _, _ = stripped.partition("=")
                if k.strip() == key:
                    lines.append(f"{key}={value}")
                    replaced = True
                    continue
            lines.append(line)

    if not replaced:
        if header and not lines:
            lines.append(header)
        lines.append(f"{key}={value}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.chmod(mode)
    tmp.rename(path)


@agent.command(name="key")
@click.option("--reveal", is_flag=True, help="Show the full key in plaintext.")
@click.option(
    "--rotate", is_flag=True, help="Generate a new key, update configs, and restart."
)
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
def key_command(reveal: bool, rotate: bool, yes: bool) -> None:
    """Show or rotate the API key for model serving.

    \b
    Without flags, shows the current key (masked).
    With --reveal, shows the full key.
    With --rotate, performs a full key rotation:
      1. Generates a new API key.
      2. Saves to the home credentials file (mode 600, owner-only).
      3. Updates ~/.hermes/.env with OPENAI_API_KEY.
      4. Restarts the model server with the new key.

    Access control: the key file is mode 600 (owner read/write
    only).  Distribute the key to team members out-of-band;
    they store it in their own ~/.hermes/.env.
    """
    site = SiteConfig.from_env()
    key_path = site.api_key_file

    if not rotate:
        # Show mode
        try:
            token = _read_key_file(key_path)
        except PermissionError:
            raise click.ClickException(
                f"Permission denied: {key_path}\nOnly the key owner can read this file."
            ) from None

        if not token:
            console.print(f"No key configured at {key_path}")
            console.print("Generate one with: imas-ambix agent key --rotate")
            return

        console.print(f"File: {key_path}")
        console.print(f"Key:  {token if reveal else _mask_key(token)}")
        if not reveal:
            console.print("(use --reveal to show the full key)")
        return

    # Rotate mode
    import secrets
    import time as _time

    from imas_ambix.agent.slurm import generate_serve_script, submit_script

    existing = _read_key_file(key_path)

    if existing and not yes:
        console.print(f"[yellow]Current key:[/] {_mask_key(existing)}")
        if not click.confirm("Rotate to a new key?"):
            console.print("Aborted.")
            return

    token = secrets.token_urlsafe(32)

    # 1. Write to the home credentials file (owner-only)
    _update_dotenv_key(
        key_path,
        "AMBIX_AGENT_API_KEY",
        token,
        header="# Ambix agent API key — managed by 'imas-ambix agent key'",
        mode=0o600,
    )
    action = "Rotated" if existing else "Generated"
    console.print(f"[green]{action} API key[/]")
    console.print(f"  Key:  {token}")
    console.print(f"  File: {key_path} (mode 600)")

    # 2. Update ~/.hermes/.env (owner-only)
    hermes_env = Path.home() / ".hermes" / ".env"
    if hermes_env.parent.is_dir():
        _update_dotenv_key(
            hermes_env,
            "OPENAI_API_KEY",
            token,
            mode=0o600,
        )
        console.print(f"  Updated: {hermes_env} (mode 600)")
    else:
        console.print(
            f"  [yellow]~/.hermes/ not found — set OPENAI_API_KEY={token} manually[/]"
        )

    # 3. Restart model server with new key
    console.print()
    default = _default_profile()
    if not default:
        console.print(
            "[yellow]No default profile set — restart the server manually:[/]"
        )
        console.print("  imas-ambix agent serve <profile>")
        return

    try:
        profile = load_profile(default)
    except FileNotFoundError:
        console.print(f"[yellow]Profile '{default}' not found — restart manually.[/]")
        return

    # The profile's own port, as ``serve`` uses; the site default only when it
    # declares none. Rotating a key must not also move the endpoint.
    port = profile.slurm.port if profile.slurm.port is not None else site.default_port
    # Before cancelling anything: a rotation that tears the serve down and then
    # cannot bring it back leaves no endpoint at all.
    _require_engine_environment(profile, site)

    # Cancel active serve jobs selected through the shared profile filter.
    targets = [job["jobid"] for job in _profile_jobs(site, profile.slug)]
    # Read the placement before cancelling: the replacement goes back where the
    # serve being replaced sits, not onto whichever server the site lists first.
    placement = _placement_of_running_serve(site, targets[0] if targets else None)

    if targets:
        console.print(f"Cancelling {len(targets)} active job(s): " + ", ".join(targets))
        subprocess.run(
            ["scancel"] + targets,
            capture_output=True,
            text=True,
            check=False,
        )
        for _attempt in range(30):
            _time.sleep(2)
            check = subprocess.run(
                ["squeue", "-h", "-j", ",".join(targets), "-o", "%i"],
                capture_output=True,
                text=True,
                check=False,
            )
            if not check.stdout.strip():
                break
        console.print("[green]Old job(s) cancelled.[/]")

    # Submit new serve job with the new key
    script = generate_serve_script(
        profile, site, port=port, api_key=token, server=placement
    )
    try:
        job_id = submit_script(script)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc
    console.print(
        f"Submitted serve job {job_id} for {profile.slug} on port {port} "
        "(API key enabled)."
    )


@agent.command(name="clive")
@click.argument("slug", required=False, default=None)
@click.option(
    "--deploy",
    is_flag=True,
    help="Write the generated launcher under the operator's home (default action).",
)
@click.option(
    "--mode",
    type=click.Choice(("local", "hybrid"), case_sensitive=True),
    default="local",
    show_default=True,
    help="Model scope; hybrid adds the hosted frontier slots.",
)
@click.option("--print", "print_only", is_flag=True, help="Print the script to stdout.")
@click.option(
    "--path",
    "show_path",
    is_flag=True,
    help="Show the deployed path and the PATH line to add to your shell.",
)
@click.option(
    "--destination",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    metavar="PATH",
    help="Write the launcher to PATH instead of the operator's home.",
)
def clive_command(
    slug: str | None,
    deploy: bool,
    mode: str,
    print_only: bool,
    show_path: bool,
    destination: Path | None,
) -> None:
    """Generate and deploy the standalone global ``clive`` launcher.

    The distinct site-global origin is resolved from operator config at
    generation time. With no flags, deploys the launcher to
    ``~/.local/bin/clive``. A profile is consulted only when explicitly
    installing the optional OpenRouter proxy.
    """
    from imas_ambix.agent.clive import generate_clive_script

    site = SiteConfig.from_env()
    if slug is not None and mode != "hybrid":
        raise click.ClickException("A profile slug applies only with --mode hybrid.")
    proxy_native_release = None
    if mode == "hybrid":
        proxy_native_release = _load_profile(slug).model.served_name
    clive_script = generate_clive_script(
        site, mode=mode, openrouter_native_release=proxy_native_release
    )
    deploy_path = destination or site.clive_path

    if print_only:
        # Emit verbatim (no rich newline/markup), byte-identical to deploy.
        click.echo(clive_script, nl=False)
        return

    if show_path:
        console.print(f"clive:    {deploy_path}")
        console.print(f"Global endpoint: {site.global_origin}")
        console.print("Add to your ~/.bashrc to run as a bare command:")
        console.print(
            f"  [dim][[ -d {deploy_path.parent} ]] && "
            f'export PATH="{deploy_path.parent}:$PATH"[/]'
        )
        return

    # Default action: deploy the launcher from the repository into the
    # operator's home, where no worker holds a write bit.
    _ = deploy  # deploy is the default; the flag is for explicitness only
    launcher_directory_preflight(deploy_path)
    _deploy_launcher("clive", deploy_path, clive_script)

    if mode == "hybrid":
        assert proxy_native_release is not None
        _deploy_openrouter_proxy(site, proxy_native_release)

    console.print(f"  Global endpoint: {site.global_origin}")
    console.print("  PATH line: [cyan]imas-ambix agent clive --path[/]")


def _deploy_openrouter_proxy(site: SiteConfig, native_release: str) -> None:
    """Install the explicitly requested per-user proxy artifacts and unit."""
    from imas_ambix.agent.litellm_config import generate_litellm_config
    from imas_ambix.agent.litellm_service import (
        generate_litellm_env_helper,
        generate_litellm_service,
    )

    executable = Path.home() / ".local" / "bin" / "litellm"
    if not executable.is_file():
        raise click.ClickException(
            f"LiteLLM is absent at {executable}; "
            "use plain clive for the global release."
        )

    _deploy_launcher(
        "litellm_config.yaml",
        site.litellm_config_path,
        generate_litellm_config(site, native_release),
        0o644,
    )
    _deploy_launcher(
        "imas-ambix-llm-env.sh",
        site.litellm_env_helper_path,
        generate_litellm_env_helper(site),
    )

    service_path = site.litellm_service_path
    try:
        service_path.parent.mkdir(parents=True, exist_ok=True)
        service_path.write_text(generate_litellm_service(site), encoding="utf-8")
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    except OSError as exc:
        raise click.ClickException(
            f"Could not install the OpenRouter proxy unit: {exc}. "
            "Use plain clive for the global release."
        ) from exc
    console.print(f"[green]Installed[/] {service_path.name} (per-user systemd unit)")


def _deploy_launcher(name: str, path, content: str, mode: int = 0o755) -> None:
    """Write a generated artifact to *path*, or raise.

    Both the directory and the file are created without group or other write
    so a deployed artifact cannot be replaced by another user. The group is
    not remapped: every deploy target is under the operator's own home, where
    only that account reads the file.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
        path.write_text(content, encoding="utf-8")
        path.chmod(mode)
    except OSError as exc:
        raise click.ClickException(f"Failed to deploy {name} to {path}: {exc}") from exc
    console.print(f"[green]Deployed {name}[/] → {path}")


def launcher_directory_preflight(path: Path) -> None:
    """Refuse a launcher deploy into a directory group or other can write.

    The launcher sits on every agent's ``PATH`` and is executed by every
    worker, so a directory a group or other user can write lets any of them
    replace the executable the fleet runs. The deployment target is the
    operator's own home; a shared project directory is exactly the case this
    refuses. A directory that does not exist yet is not refused -- it is
    created with no group or other write bit -- so the check names only a
    directory that already exists in an unsafe state.
    """
    directory = path.parent
    try:
        mode = directory.stat().st_mode
    except FileNotFoundError:
        return
    if mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise click.ClickException(
            f"Refusing to deploy {path.name} into {directory}: the directory "
            f"is {stat.filemode(mode)}, so any group or other user could "
            "replace the launcher every agent runs. Deploy under the "
            "operator's home instead."
        )


WEIGHTS_INDEX_NAME = "model.safetensors.index.json"


def weights_preflight(profile: ModelProfile, site: SiteConfig) -> list[str]:
    """Return the weight files a serve would need and cannot find.

    The index names every shard the checkpoint is loaded from, so an index
    without one of its shards fails the load after the lane has been paused
    and the old engine cancelled. Reading the index before anything is
    touched turns that into a refusal that costs nothing. An empty list
    means the checkpoint is complete as far as its own index describes it.
    """
    import json

    model_dir = site.model_dir(profile)
    index = model_dir / WEIGHTS_INDEX_NAME
    if not index.is_file():
        return [str(index)]
    try:
        mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    except (OSError, ValueError, KeyError, TypeError):
        return [f"{index} (does not name any shard)"]
    if not isinstance(mapping, dict):
        return [f"{index} (does not name any shard)"]
    missing = {
        str(shard)
        for shard in mapping.values()
        if not (model_dir / str(shard)).is_file()
    }
    return [str(model_dir / shard) for shard in sorted(missing)]


def _completion_verdict(
    base_url: str,
    expected_origin: str,
    model: str,
    api_key: str | None,
    *,
    routed: bool = False,
) -> bool:
    """Require a real multi-hundred-token completion from one engine.

    A routed reading counts only when the router names the engine under test
    in ``x-ambix-upstream``, so a healthy old engine cannot pass the check for
    a replacement that never came up.
    """
    import json
    import urllib.request

    payload = json.dumps(
        {
            "model": model,
            "max_tokens": 400,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write twenty numbered lines about tokamak equilibrium."
                    ),
                }
            ],
        }
    ).encode()
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={
            "Content-Type": "application/json",
            **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            result = json.load(response)
            if (
                routed
                and response.headers.get("x-ambix-upstream", "").rstrip("/")
                != expected_origin
            ):
                return False
    except Exception:
        return False
    usage = result.get("usage", {})
    choice = (result.get("choices") or [{}])[0]
    return usage.get("completion_tokens", 0) >= 200 and choice.get("finish_reason") in {
        "stop",
        "length",
    }


def _dialect_probe_failures(
    base_url: str, model: str, api_key: str | None
) -> list[str]:
    """Run both serving probes against one origin and name the failures."""
    from imas_ambix.agent import bench

    failures: list[str] = []
    if not bench.check_tool_call(base_url, model, api_key=api_key).ok:
        failures.append("tool_call")
    if not bench.check_tool_use(base_url, model, api_key=api_key).ok:
        failures.append("tool_use")
    return failures


def _serving_validator(
    profile: ModelProfile,
    api_key: str | None,
    router_origin: str | None,
    job_url: Callable[[str], str],
) -> Callable[..., bool]:
    """Build the ``validate`` callback the reload cycles call.

    A replacement is accepted only when it both completes and answers a tool
    call in each dialect: the OpenAI shape a bench speaks and the Anthropic
    shape the interactive harness speaks.
    """

    def validate(job_id: str, *, routed: bool = False) -> bool:
        expected_origin = job_url(job_id)
        base_url = router_origin if routed else expected_origin
        if not base_url or not expected_origin:
            return False
        if not _completion_verdict(
            base_url,
            expected_origin,
            profile.model.served_name,
            api_key,
            routed=routed,
        ):
            return False
        return not _dialect_probe_failures(base_url, profile.model.served_name, api_key)

    return validate


@agent.command()
@click.option(
    "--mode",
    type=click.Choice(["auto", "overlap", "pause"]),
    default="auto",
    show_default=True,
    help="Overlap only with router support and room for a second serve; "
    "otherwise pause.",
)
@click.option(
    "--reason",
    required=True,
    help="Why the serving lane is being paused.",
)
@click.option(
    "--force",
    is_flag=True,
    help="Cancel the running serve outright instead of signalling its engine "
    "and waiting for the job to leave the queue. This is the form that can "
    "outlast UnkillableStepTimeout and drain the node, so it is opt-in.",
)
@click.argument("slug", required=False, default=None)
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the SLURM script instead of submitting it.",
)
@click.option(
    "--port",
    type=click.IntRange(1, 65535),
    default=None,
    help="Port to expose on the compute node.",
)
@click.option(
    "--api-key",
    "api_key",
    default=None,
    help="API key for authenticating client requests (also AMBIX_AGENT_API_KEY).",
)
@click.option(
    "--auth",
    "auth",
    is_flag=True,
    help="Require an API key on /v1/* requests, resolved from --api-key, "
    "AMBIX_AGENT_API_KEY, or the home credentials file. The default is open "
    "endpoint: the cluster is already the authentication boundary, and a key "
    "readable only inside one storage group would lock consumers out of it.",
)
@click.option(
    "--gpus",
    type=int,
    default=None,
    help="Override number of GPUs (and tensor-parallel size). "
    "Scales cpus and memory proportionally from the profile default.",
)
@click.option(
    "--cpus",
    type=click.IntRange(1, 64),
    default=None,
    help="Override host cores, applied after any --gpus scaling. This node "
    "carries two overlapping 30-core reservations, so cores are the scarce "
    "resource a serve competes for: an inference server spends most of its "
    "time blocked on the device, and the proportional default reserves cores "
    "a co-running job could use. Probe with `srun --test-only` before "
    "committing to a value.",
)
@click.option(
    "--time",
    "time_limit",
    default=None,
    help="SLURM walltime for this serve, e.g. 3:00:00. Declaring far more than "
    "the work needs makes the scheduler plan the node as occupied for that "
    "long, so short jobs from other users pend behind it. Set it for a "
    "measurement run; the profile default suits a persistent service.",
)
@click.option(
    "--no-speculative",
    is_flag=True,
    help="Serve without speculative decoding. Drafting only pays for itself "
    "when acceptance is high and the batch is large enough to amortise the "
    "draft pass; below that it costs decode rate, so measure both ways.",
)
@click.option(
    "--dspark-block-size",
    "dspark_block_size",
    type=click.IntRange(min=1),
    default=None,
    help="Override the DSpark draft block size — the tokens drafted per step — "
    "for this launch. Each depth is a launch setting rather than a request "
    "parameter, so a sweep across depths cycles the serve once per value "
    "instead of editing the profile.",
)
def restart(
    slug: str | None,
    dry_run: bool,
    port: int | None,
    api_key: str | None,
    auth: bool,
    gpus: int | None,
    cpus: int | None,
    no_speculative: bool,
    dspark_block_size: int | None,
    time_limit: str | None,
    reason: str,
    mode: str = "auto",
    force: bool = False,
) -> None:
    """Replace a serving engine by validated overlap or a bounded router pause."""
    from imas_ambix.agent.slurm import generate_serve_script

    profile = _load_profile(slug)
    # The replacement keeps the placement the running serve holds, and that
    # placement is resolved before the card count narrows the profile: a
    # profile may describe a topology per server, and the replacement must be
    # generated from the topology its own server declares. A job with no
    # registration leaves the placement unknown, which is not a reason to
    # refuse the card count: the topology then comes from the card count alone,
    # as it did when a profile could describe one generation of cards.
    site = SiteConfig.from_env()
    jobs = _profile_jobs(site, profile.slug)
    old_job = jobs[0] if len(jobs) == 1 else None
    placement = _placement_of_running_serve(
        site, old_job["jobid"] if old_job is not None else None
    )
    if gpus is not None:
        try:
            profile = _scale_profile(
                profile, gpus, server=placement.name if placement else None
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    if cpus is not None:
        profile = profile.model_copy(
            update={"slurm": profile.slurm.model_copy(update={"cpus": cpus})}
        )
    if time_limit:
        profile = profile.model_copy(
            update={
                "slurm": profile.slurm.model_copy(update={"time_serve": time_limit})
            }
        )
    if no_speculative and dspark_block_size is not None:
        raise click.ClickException(
            "--no-speculative disables drafting, so it cannot be combined with "
            "--dspark-block-size; pass one of the two."
        )
    if dspark_block_size is not None:
        profile = _override_dspark_block_size(profile, dspark_block_size)
    if no_speculative:
        profile = _without_speculation(profile)
    resolved_port = (
        port
        if port is not None
        else profile.slurm.port
        if profile.slurm.port is not None
        else site.default_port
    )
    resolved_key = _resolve_serve_auth(auth, api_key, site)
    settings_changed: dict[str, object] = {}
    if gpus is not None:
        settings_changed["gpus"] = gpus
    if cpus is not None:
        settings_changed["cpus"] = cpus
    if port is not None:
        settings_changed["port"] = resolved_port
    if auth or api_key is not None:
        settings_changed["auth"] = "enabled"
    if no_speculative:
        settings_changed["speculative"] = "disabled"
    if dspark_block_size is not None:
        settings_changed["dspark_block_size"] = dspark_block_size
    if time_limit is not None:
        settings_changed["time_limit"] = time_limit
    if not dry_run:
        _require_engine_environment(
            profile,
            site,
            required_credentials=_serve_required_credentials(auth, api_key),
        )

    missing_weights = weights_preflight(profile, site)
    if missing_weights:
        verdict = "Weights preflight failed; missing " + ", ".join(missing_weights)
        if dry_run:
            console.print(verdict, markup=False)
            return
        raise click.ClickException(verdict)

    jobs = _profile_jobs(site, profile.slug)
    if len(jobs) != 1 and not dry_run:
        ids = ", ".join(job["jobid"] for job in jobs) or "none"
        raise click.ClickException(
            f"restart requires exactly one matching serve job; found {len(jobs)}: {ids}"
        )
    old_job = jobs[0] if len(jobs) == 1 else None
    if old_job is not None and old_job["state"] != "RUNNING":
        raise click.ClickException(
            f"matching serve job {old_job['jobid']} is not RUNNING"
        )
    pause_script = generate_serve_script(
        profile, site, port=resolved_port, api_key=resolved_key, server=placement
    )
    if dry_run:
        console.print(
            f"Dry run: would replace job {old_job['jobid'] if old_job else 'none'}",
            markup=False,
        )
        console.print(
            f"Weights preflight: ok ({WEIGHTS_INDEX_NAME} and every shard it names)",
            markup=False,
        )
        console.print(
            f"Mode {mode}: overlap requires held-registrations and node-wide room. "
            "Overlap: submit held on a free port, RUNNING, ready, validate, release, "
            "confirm router upstream, cancel old job by id, publish. "
            "Pause: save rollback, pause, drain, cancel by id, submit, RUNNING, "
            "ready, validate or roll back, resume.",
            markup=False,
        )
        console.print(pause_script, markup=False, highlight=False, soft_wrap=True)
        return

    # Before any cancel: a restart whose replacement has nowhere to run must
    # leave the running serve serving.
    target_partition = (
        placement.partition if placement else site.resolve_server(None).partition
    )
    _refuse_when_partition_cannot_host(target_partition, cancelling=True)

    selected_mode, router_origin = _restart_mode(profile, site, mode, resolved_key)
    script = pause_script
    if selected_mode == "overlap":
        resolved_port = _overlap_port(site, old_job, resolved_port)
        script = generate_serve_script(
            profile,
            site,
            port=resolved_port,
            api_key=resolved_key,
            held=True,
            server=placement,
        )
    _execute_restart_cycle(
        profile,
        site,
        old_job,
        script,
        resolved_key,
        resolved_port,
        reason,
        settings_changed,
        mode=selected_mode,
        router_origin=router_origin,
        fallback_script=pause_script if mode == "auto" else None,
        force=force,
    )


def _restart_mode(
    profile: ModelProfile, site: SiteConfig, mode: str, api_key: str | None
) -> tuple[str, str | None]:
    """Ask the running router and scheduler before choosing overlap."""
    import urllib.request

    from imas_ambix.agent.slurm import overlap_room

    if mode == "pause":
        return "pause", None
    origins = {
        f"http://{node}:{port}"
        for job in _running_jobs(site)
        if job.get("state") == "RUNNING"
        and (node := _job_node(job))
        and (port := _router_port(job.get("comment", "")))
    }
    origin = next(iter(origins)) if len(origins) == 1 else site.router_origin
    supported = False
    try:
        request = urllib.request.Request(
            f"{origin}/v1/models",
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )
        with urllib.request.urlopen(request, timeout=5) as response:
            features = response.headers.get("x-ambix-router-features", "")
            supported = "held-registrations" in features.replace(",", " ").split()
    except (OSError, ValueError):
        pass
    reason = "router does not advertise held-registrations"
    if supported:
        room, reason = overlap_room(profile, site)
        if room:
            return "overlap", origin
    if mode == "overlap":
        raise click.ClickException(f"overlap unavailable: {reason}")
    console.print(f"Using paused restart: {reason}", markup=False)
    return "pause", origin


def _overlap_port(site: SiteConfig, old_job: dict[str, str], preferred: int) -> int:
    """Choose an unreserved port whose listener explicitly refuses a connection."""
    import socket

    result = subprocess.run(
        ["squeue", "-h", "-w", site.gpu_host, "-o", "%k"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if result.returncode:
        raise click.ClickException(
            result.stderr.strip() or "cannot inspect serve ports"
        )
    occupied = {
        port
        for line in result.stdout.splitlines()
        if (port := _serve_port(line.strip()) or _router_port(line.strip()))
    }
    old_port = _serve_port(old_job.get("comment", "")) or _batch_script_port(
        old_job["jobid"]
    )
    if old_port is None:
        raise click.ClickException("cannot establish the running serve's port")
    occupied.add(old_port)
    for port in range(preferred, min(preferred + 128, 65536)):
        if port in occupied:
            continue
        try:
            with socket.create_connection((site.gpu_host, port), timeout=1):
                continue
        except ConnectionRefusedError:
            return port
        except OSError as error:
            raise click.ClickException(f"cannot verify a free port: {error}") from error
    raise click.ClickException("no free port available for overlap")


def _engine_running_requests(
    origin: str, api_key: str | None, *, timeout: float
) -> int | None:
    """Read the old engine's gauges; absent or failed evidence is never zero."""
    import zlib

    from imas_ambix.agent import engine_metrics, lane

    try:
        body = lane.fetch_engine_metrics(origin, api_key=api_key, timeout=timeout)
    except (OSError, ValueError, EOFError, zlib.error):
        # A body that claims gzip or deflate but is truncated or corrupt fails
        # while decoding, and that failure is evidence of a bad reading rather
        # than of a drained engine. None keeps the drain polling instead of
        # aborting the overlap on an unreadable scrape.
        return None
    return engine_metrics.running_requests(body)


def _execute_restart_cycle(
    profile: ModelProfile,
    site: SiteConfig,
    old_job: dict[str, str],
    script: str,
    resolved_key: str | None,
    resolved_port: int,
    reason: str,
    settings_changed: dict[str, object],
    *,
    mode: str = "pause",
    router_origin: str | None = None,
    fallback_script: str | None = None,
    force: bool = False,
) -> None:
    """Bind scheduler, gate, lane and completion interfaces for one reload."""
    import json
    import tempfile
    import time

    from imas_ambix.agent import reload as reload_module
    from imas_ambix.agent.registry import release_registration
    from imas_ambix.agent.slurm import submit_script

    lane_path = Path(site.endpoint_document).with_name("lane.json")
    gate_path = _gate_document_path(site)
    with tempfile.TemporaryDirectory(
        prefix="ambix-reload-", dir=os.environ.get("TMPDIR")
    ) as scratch:
        rollback_file = Path(scratch) / "rollback.sh"
        saved = subprocess.run(
            ["scontrol", "write", "batch_script", old_job["jobid"], str(rollback_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if saved.returncode != 0 or not rollback_file.is_file():
            raise click.ClickException(
                saved.stderr.strip() or "could not save the running serve batch script"
            )
        rollback_script = rollback_file.read_text(encoding="utf-8")

        def read_lane() -> dict[str, object]:
            return json.loads(lane_path.read_text(encoding="utf-8"))

        def read_jobs() -> list[dict[str, str]]:
            return _profile_jobs(site, profile.slug)

        def do_cancel(job_id: str) -> None:
            still_queued = _stop_serve_jobs([job_id], force=force)
            if still_queued:
                raise RuntimeError(
                    f"job {job_id} is still queued after "
                    f"{STOP_SIGNAL_WAIT_SECONDS:.0f}s"
                )

        def do_submit(batch: str) -> str:
            return submit_script(batch)

        def do_pause(why: str) -> None:
            _pause_gate(gate_path, why)

        def do_resume() -> None:
            _resume_gate(gate_path)

        def job_running(job_id: str) -> bool:
            return any(
                row["jobid"] == job_id and row["state"] == "RUNNING"
                for row in _running_jobs(site, job_ids=(job_id,))
            )

        def job_url(job_id: str) -> str:
            row = next(
                (
                    item
                    for item in _running_jobs(site, job_ids=(job_id,))
                    if item["jobid"] == job_id
                ),
                None,
            )
            if row is None or row["state"] != "RUNNING":
                return ""
            port_value = _serve_port(row.get("comment", "")) or resolved_port
            return f"http://{row['node']}:{port_value}"

        def is_ready(job_id: str) -> bool:
            base_url = job_url(job_id)
            return (
                bool(base_url)
                and _probe_endpoint(base_url, resolved_key).readiness == "ready"
            )

        validate = _serving_validator(profile, resolved_key, router_origin, job_url)

        def paused_cycle(batch: str) -> reload_module.ReloadResult:
            return reload_module.run_reload(
                profile=profile.slug,
                script=batch,
                rollback_script=rollback_script,
                old_job_id=old_job["jobid"],
                dry_run=False,
                read_jobs=read_jobs,
                cancel=do_cancel,
                submit=do_submit,
                read_lane=read_lane,
                read_gate=lambda: _read_gate_document(gate_path),
                pause=do_pause,
                resume=do_resume,
                job_running=job_running,
                ready=is_ready,
                validate=validate,
                clock=time.monotonic,
                sleep=time.sleep,
                record_path=lane_path.with_name("lane-cycles.jsonl"),
                reason=reason,
                settings_changed=settings_changed,
            )

        try:
            if mode == "overlap":
                old_node = _job_node(old_job)
                old_port = _serve_port(
                    old_job.get("comment", "")
                ) or _batch_script_port(old_job["jobid"])
                if old_node is None or old_port is None:
                    raise RuntimeError(
                        "cannot establish the old engine's metrics origin"
                    )
                old_origin = f"http://{old_node}:{old_port}"

                def job_state(job_id: str) -> str:
                    return next(
                        (
                            row["state"]
                            for row in _running_jobs(site, job_ids=(job_id,))
                            if row["jobid"] == job_id
                        ),
                        "",
                    )

                def cancel_overlap(job_id: str) -> None:
                    do_cancel(job_id)
                    deadline = time.monotonic() + 60
                    while _running_jobs(site, job_ids=(job_id,)):
                        if time.monotonic() >= deadline:
                            raise RuntimeError(
                                f"cancelled job {job_id} has not left the queue"
                            )
                        time.sleep(2)
                    _remove_cancelled_registrations(site, [job_id])

                try:
                    result = reload_module.run_overlap(
                        script=script,
                        old_job_id=old_job["jobid"],
                        submit=do_submit,
                        cancel=cancel_overlap,
                        job_state=job_state,
                        ready=is_ready,
                        validate=validate,
                        release=lambda job_id: release_registration(
                            job_id, site.serve_registry_dir
                        ),
                        confirm=lambda job_id: validate(job_id, routed=True),
                        read_old_running=lambda timeout: _engine_running_requests(
                            old_origin, resolved_key, timeout=timeout
                        ),
                        publish=lambda: _republish_endpoint_document(site),
                        record_path=lane_path.with_name("lane-cycles.jsonl"),
                        settings_changed=settings_changed,
                    )
                except reload_module.OverlapPendingError:
                    if fallback_script is None:
                        raise
                    deadline = time.monotonic() + 60
                    while len(_profile_jobs(site, profile.slug)) != 1:
                        if time.monotonic() >= deadline:
                            raise RuntimeError(
                                "pending replacement has not left the queue"
                            ) from None
                        time.sleep(2)
                    result = paused_cycle(fallback_script)
            else:
                result = paused_cycle(script)
        except Exception as error:
            raise click.ClickException(str(error)) from error
    console.print(
        f"Serving reload {result.outcome}; replaced {result.old_job_id}, "
        f"new job {result.new_job_id}.",
        markup=False,
    )
    if result.old_drain_timed_out:
        console.print(
            "[yellow]Old engine did not report zero running requests within "
            "10 minutes; in-flight requests may have been cut.[/]"
        )


@agent.command()
@click.argument("slug", required=False)
@click.option(
    "--url", default=None, help="Server base URL (default: from site config)."
)
@click.option(
    "--model",
    "model_name",
    default=None,
    help="Model name for API requests.",
)
@click.option(
    "--api-key",
    default=None,
    help="API key for authenticated endpoints (or set AMBIX_AGENT_API_KEY).",
)
@click.option(
    "--category",
    multiple=True,
    type=click.Choice(
        ["throughput", "prefill", "context", "tools", "reasoning", "concurrency"]
    ),
    help="Categories to run (default: all).",
)
@click.option("--repeat", type=int, default=1, help="Repeat each test N times.")
@click.option(
    "--levels",
    "levels",
    default=None,
    help="Comma-separated concurrency ladder for the concurrency category, in "
    "the order to sweep it, e.g. 4,8,12,16,20,24,28,32,36. Default: "
    "1,2,4,8,16,32. The throughput knee is a property of the serve, so a sweep "
    "around it passes its own ladder rather than inheriting the default.",
)
@click.option(
    "--max-context", type=int, default=None, help="Max context for context tests."
)
@click.option("--json", "json_output", is_flag=True, help="Output raw JSON only.")
@click.option(
    "--output",
    "output_path",
    type=click.Path(),
    default=None,
    help="Write JSON results to file (default: ~/.local/share/ambix/bench/).",
)
@click.option("--no-save", is_flag=True, help="Disable auto-saving results.")
@click.option("--warmup/--no-warmup", default=True, help="Run warmup request.")
def bench(
    slug: str | None,
    url: str | None,
    model_name: str | None,
    api_key: str | None,
    category: tuple[str, ...],
    repeat: int,
    levels: str | None,
    max_context: int | None,
    json_output: bool,
    output_path: str | None,
    no_save: bool,
    warmup: bool,
) -> None:
    """Comprehensive LLM benchmark suite.

    \b
    Run with defaults (uses default profile + site GPU host):
        imas-ambix agent bench

    \b
    Run against any endpoint:
        imas-ambix agent bench --url http://host:18800 --model my-model

    Results are auto-saved to ~/.local/share/ambix/bench/ unless --no-save.
    """
    import json as json_mod
    import urllib.error
    import urllib.request

    from imas_ambix.agent.bench import _auth_headers, run_benchmark

    resolved_key = _resolve_api_key(api_key)
    status_console = stderr_console if json_output else console

    # Resolve base_url and model — try slug, then default profile, then url-only
    resolved_slug = slug or _default_profile()
    serve_job: str | None = None
    if resolved_slug:
        profile = _load_profile(resolved_slug)
        # Attribute the run to the deployment that is actually serving, not to
        # the profile's default card count.
        serve_gpus, serve_job = _running_serve_gpus(
            resolved_slug, SiteConfig.from_env()
        )
        if serve_gpus:
            # Resolve exactly as the serve path does. for_gpus alone only
            # applies a DECLARED variant, so a card count reached by
            # proportional scaling kept the profile's default width and the
            # run was filed under the wrong topology.
            profile = _scale_profile(profile, serve_gpus)
        base_url = url or _default_url() or "http://localhost:18800"
        model = model_name or profile.model.served_name
    elif url:
        profile = None
        base_url = url
        model = model_name or "default"
    else:
        raise click.ClickException(
            "Provide a profile slug or --url. "
            "Example: imas-ambix agent bench deepseek-v4-flash"
        )

    # Health check with auth
    try:
        req = urllib.request.Request(
            f"{base_url}/v1/models", headers=_auth_headers(resolved_key)
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            models_data = json_mod.loads(resp.read())
            available = [m["id"] for m in models_data.get("data", [])]
            if model not in available and available:
                status_console.print(
                    f"[yellow]Warning:[/] '{model}' not in server models: {available}"
                )
                model = available[0]
                status_console.print(f"Using '{model}' instead.")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise click.ClickException(f"Cannot reach server at {base_url}: {exc}") from exc

    cats = list(category) if category else None
    concurrency_levels = _concurrency_levels(levels) if levels else None

    status_console.print(f"\n[bold]Benchmarking[/] {model} at {base_url}")
    if cats:
        status_console.print(f"Categories: {', '.join(cats)}")
    status_console.print()

    report: BenchReport = run_benchmark(
        base_url,
        model,
        categories=cats,
        repeat=repeat,
        max_context=max_context,
        warmup=warmup,
        api_key=resolved_key,
        # Without this the saved run records no serving configuration, and an
        # unattributable run cannot be compared against another.
        profile=profile,
        serve_job_id=serve_job,
        concurrency_levels=concurrency_levels,
    )

    # Auto-save results
    save_path: Path | None = None
    if output_path:
        save_path = Path(output_path)
    elif not no_save:
        import datetime as _dt

        bench_dir = Path.home() / ".local" / "share" / "ambix" / "bench"
        bench_dir.mkdir(parents=True, exist_ok=True)
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = bench_dir / f"{model}_{ts}.json"

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(report.to_json(), encoding="utf-8")

    # JSON-only output
    if json_output:
        console.print(report.to_json(), markup=False, highlight=False, soft_wrap=True)
        if save_path:
            stderr_console.print(f"[dim]Results saved to {save_path}[/]")
        return

    # Rich per-category tables
    _render_report(report, model, repeat)

    if save_path:
        console.print(f"\n[dim]Results saved to {save_path}[/]")


@agent.command()
@click.argument("slug", required=False)
@click.option(
    "--url", default=None, help="Server base URL (default: from site config)."
)
@click.option(
    "--api-key",
    default=None,
    help="API key for authenticated endpoints (or set AMBIX_AGENT_API_KEY).",
)
@click.option("--interval", type=float, default=5.0, help="Seconds between samples.")
@click.option(
    "--duration",
    "duration_s",
    type=float,
    default=None,
    help="Stop after N seconds (default: run until interrupted).",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(),
    default=None,
    help=(
        "Receipts file path (default: the site's receipts directory, "
        "$AMBIX_AGENT_BASE_DIR/agents/receipts, resolved by "
        "watch.default_record_dir through the site configuration; "
        "AMBIX_AGENT_BASE_DIR itself defaults to /work/projects/imas_gpu, and "
        "the file is named <slug>.jsonl)."
    ),
)
def receipts(
    slug: str | None,
    url: str | None,
    api_key: str | None,
    interval: float,
    duration_s: float | None,
    output_path: str | None,
) -> None:
    """Continuously record serving throughput and speculative-decode receipts.

    Samples the engine's ``/metrics`` on an interval and appends one JSON row
    per sample to a durable, append-only file, so a serve's whole life is a
    readable record rather than something reconstructed afterwards from a
    terminal benchmark summary.

    \b
    Record against a running deployment for one minute:
        imas-ambix agent receipts deepseek-v4-flash --duration 60

    \b
    Record against any endpoint:
        imas-ambix agent receipts --url http://host:18800 --duration 60
    """
    from imas_ambix.agent.serving_receipts import record_receipts

    resolved_key = _resolve_api_key(api_key)
    resolved_slug = slug or _default_profile()
    profile = None
    serve_job: str | None = None
    if resolved_slug:
        profile = _load_profile(resolved_slug)
        serve_gpus, serve_job = _running_serve_gpus(
            resolved_slug, SiteConfig.from_env()
        )
        if serve_gpus:
            profile = _scale_profile(profile, serve_gpus)
        base_url = url or _default_url() or "http://localhost:18800"
    elif url:
        base_url = url
    else:
        raise click.ClickException(
            "Provide a profile slug or --url. "
            "Example: imas-ambix agent receipts deepseek-v4-flash"
        )

    if output_path:
        receipts_path = Path(output_path)
    else:
        # Resolve as the launched recorder and the reader do, so the manual
        # path and the discovered record are one directory by construction
        # rather than two spellings that happen to agree.
        from imas_ambix.agent.watch import default_record_dir

        name = profile.slug if profile is not None else "endpoint"
        receipts_path = default_record_dir() / f"{name}.jsonl"
    receipts_path.parent.mkdir(parents=True, exist_ok=True)

    console.print(
        f"[bold]Recording receipts[/] from {base_url}/metrics "
        f"every {interval}s to {receipts_path}"
    )
    rows_written = record_receipts(
        base_url,
        receipts_path,
        interval_s=interval,
        duration_s=duration_s,
        api_key=resolved_key,
        profile=profile,
        serve_job_id=serve_job,
    )
    console.print(f"Wrote {rows_written} receipt rows to {receipts_path}")


@agent.command(name="watch")
@click.option(
    "--record",
    "record_dir",
    type=click.Path(),
    default=None,
    help=(
        "Receipts directory to read (default: the site's receipts directory, "
        "$AMBIX_AGENT_BASE_DIR/agents/receipts, resolved by "
        "watch.default_record_dir through the site configuration; "
        "AMBIX_AGENT_BASE_DIR itself defaults to /work/projects/imas_gpu)."
    ),
)
@click.option(
    "--index",
    "index_path",
    type=click.Path(),
    default=None,
    help=(
        "Local index to query (default: AMBIX_WATCH_INDEX, then "
        "FLEET_RUNTIME_DIR/ambix/watch-index.sqlite3; otherwise published watch.json)."
    ),
)
@click.option("--json", "as_json", help="Emit the figures as JSON.", is_flag=True)
@click.option(
    "--live",
    "as_live",
    is_flag=True,
    help=(
        "With --json, emit only the lane, live and callers blocks, read from the "
        "published lane document, one receipt tail and the router's request "
        "record without opening the index."
    ),
)
def watch(
    record_dir: str | None,
    index_path: str | None,
    as_json: bool,
    as_live: bool,
) -> None:
    """Render the serving panels from the recorded receipts.

    The panels are derived from the append-only receipt record, never from a
    live probe: this reads what the recorder already wrote and queries it
    through a disposable local index, and it neither spawns a sampler for the
    serve's cards nor keeps a ledger of its own. The rendered view lives in
    the ``llm-watch`` console script, so this command without ``--json``
    prints one line pointing there rather than drawing the panels itself;
    ``--json`` still emits the figures this command derives.

    \b
    Read a specific record, and emit the figures as JSON:
        imas-ambix agent watch --record /path/to/receipts --json

    \b
    Emit only the lane, live and callers blocks, without opening the index:
        imas-ambix agent watch --json --live
    """
    from imas_ambix.agent import index_placement
    from imas_ambix.agent import watch as watch_mod

    if as_live and not as_json:
        raise click.UsageError("--live requires --json")

    import json as _json

    if as_live:
        click.echo(
            _json.dumps(watch_mod.live_document(record_dir=record_dir), indent=2)
        )
        return
    if not as_json:
        click.echo(
            "The watch panels are rendered by llm-watch; "
            "run 'llm-watch', or 'imas-ambix agent watch --json' for the figures."
        )
        return
    if index_placement.resolve_index_path(index_path) is None:
        click.echo(watch_mod.PUBLISHED_WATCH_PATH.read_text(encoding="utf-8"), nl=False)
        return
    click.echo(
        _json.dumps(
            watch_mod.watch_document(record_dir=record_dir, index_path=index_path),
            indent=2,
        )
    )


@agent.command(name="caller-owners")
@click.option(
    "--host",
    "hosts",
    multiple=True,
    help="Client host whose socket table to read. Repeatable; "
    "default: AMBIX_AGENT_CALLER_HOSTS, else the hosts in the recent request record.",
)
@click.option(
    "--router",
    "router_origin",
    default=None,
    help="Router origin to map connections to (default: the published router origin).",
)
@click.option(
    "--map",
    "map_path",
    type=click.Path(),
    default=None,
    help=(
        "Caller-owner map to read or write (default: under this account's state home)."
    ),
)
@click.option(
    "--document",
    "document_path",
    type=click.Path(),
    help="Callers document to write (default: beside the map).",
)
@click.option(
    "--life",
    "life_seconds",
    type=float,
    default=None,
    help="How long a written page stands for, in seconds.",
)
@click.option(
    "--timeout",
    "read_timeout",
    type=float,
    default=None,
    help="Bound on one host's read, in seconds.",
)
@click.option(
    "--refresh",
    is_flag=True,
    help="Read every host, write the map, and rebuild the callers document.",
)
@click.option("--json", "as_json", is_flag=True, help="Emit the result as JSON.")
def caller_owners(
    hosts: tuple[str, ...],
    router_origin: str | None,
    map_path: str | None,
    document_path: str | None,
    life_seconds: float | None,
    read_timeout: float | None,
    refresh: bool,
    as_json: bool,
) -> None:
    """Name the account that owns each caller's connection to the router.

    The request record names a caller by its peer address, which every session
    on a shared host shares. The host itself publishes the account that owns each
    open socket, so reading that host's socket table maps a caller's exact
    connection to its owner. Only the request's peer address and its source port
    are used; no caller is asked anything.

    \b
    Show the current map and where each host stands:
        imas-ambix agent caller-owners

    \b
    Read the configured hosts and rebuild the private callers document:
        imas-ambix agent caller-owners --refresh --json

    Both outputs carry account names, so the map and the document are written
    under this account's state home (mode 0600) and are never published.
    """
    import json as _json

    from imas_ambix.agent import caller_owners as owners_mod
    from imas_ambix.agent import lane_callers
    from imas_ambix.agent.profile import SiteConfig

    site = SiteConfig.from_env()
    lane_path = site.endpoint_document.with_name("lane.json")
    record_dir = Path(lane_path).parent
    now = datetime.now(UTC)

    if not refresh:
        page = owners_mod.read_map(map_path, now=now)
        if as_json:
            click.echo(_json.dumps(page, indent=2))
            return
        click.echo(
            f"{page.get('state')}: {page.get('reason') or page.get('refreshed_at')}"
        )
        for host in page.get("hosts") or []:
            click.echo(
                f"  {host.get('host')}: {host.get('state')}"
                + (f" ({host.get('reason')})" if host.get("reason") else "")
            )
        return

    origin = router_origin or site.router_origin
    published = lane_callers.publish_callers_document(
        record_dir,
        router_origin=origin,
        document_path=document_path,
        map_path=map_path,
        hosts=tuple(hosts) or None,
        now=now,
        life_seconds=life_seconds or owners_mod.DEFAULT_LIFE_SECONDS,
        timeout=read_timeout or owners_mod.DEFAULT_READ_TIMEOUT_SECONDS,
    )
    page = published["map"]
    document = published["document"]
    written = published["path"]
    if as_json:
        click.echo(_json.dumps(document, indent=2))
        return
    click.echo(
        f"{page['state']}: {len(page.get('hosts') or [])} host(s), "
        f"{len(page.get('connections') or [])} connection(s); wrote {written}"
    )
    for host in page.get("hosts") or []:
        click.echo(
            f"  {host.get('host')}: {host.get('state')}"
            + (f" ({host.get('reason')})" if host.get("reason") else "")
        )


@agent.command(name="publish-watch")
@click.option(
    "--output",
    "output_path",
    type=click.Path(),
    default=None,
    help=(
        "Where to write the document "
        "(default: ~/public/imas-ambix/watch.json, beside the lane document)."
    ),
)
@click.option(
    "--once",
    is_flag=True,
    help="Publish one document and exit.",
)
@click.option(
    "--record",
    "record_dir",
    type=click.Path(),
    default=None,
    help=(
        "Receipts directory to read (default: the site's receipts directory, "
        "$AMBIX_AGENT_BASE_DIR/agents/receipts, resolved by "
        "watch.default_record_dir through the site configuration)."
    ),
)
@click.option(
    "--index",
    "index_path",
    type=click.Path(),
    default=None,
    help=(
        "Local index to query (default: AMBIX_WATCH_INDEX, then "
        "FLEET_RUNTIME_DIR/ambix/watch-index.sqlite3; otherwise published watch.json)."
    ),
)
def publish_watch(
    output_path: str | None,
    once: bool,
    record_dir: str | None,
    index_path: str | None,
) -> None:
    """Publish the ``agent watch --json`` document once for manual use.

    Each iteration derives the full document from the recorded receipts, adds
    ``compute_seconds`` and ``published_at`` at the top level, and writes it
    atomically to the output file. A reader on another host therefore picks up
    the panels without paying the derivation, and the published file's
    ``published_at`` names the last success.

    The command prints one flushed line whether it writes the document or
    fails. A failed publication leaves the previous file byte-for-byte unchanged.

    \b
    Publish once and exit:
        imas-ambix agent publish-watch --once

    """
    from imas_ambix.agent import watch_publish

    if not once:
        raise click.UsageError(
            "publish-watch requires --once; ingest schedules publication"
        )
    output = (
        Path(output_path).expanduser()
        if output_path
        else watch_publish.default_output_path()
    )
    line = watch_publish.one_iteration(
        output, record_dir=record_dir, index_path=index_path
    )
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _utc_now() -> datetime:
    """The UTC wall clock, so a tick's stamp is testable through one seam."""
    return datetime.now(UTC)


def _publication_clock() -> float:
    """A monotonic clock for elapsed time since a successful publication."""
    return time.monotonic()


def _format_ingest_tick(report: TickReport, when: datetime) -> str:
    """One line naming what a tick discovered and what the index ingested."""
    ingest = report.ingest
    return (
        f"{when.strftime('%Y-%m-%dT%H:%M:%SZ')} ingest tick "
        f"discovered={report.files_discovered} "
        f"read={report.files_read} "
        f"skipped={report.files_skipped} "
        f"scanned={ingest.files_scanned} "
        f"inserted={ingest.rows_inserted} "
        f"duplicate={ingest.rows_duplicate} "
        f"malformed={ingest.malformed} "
        f"bytes={ingest.bytes_read}"
    )


def _emit_ingest_tick(
    report: TickReport,
    *,
    stream: TextIO | None = None,
    now: datetime | None = None,
) -> None:
    """Write one flushed line per tick, so the service log shows the loop is alive."""
    out = sys.stdout if stream is None else stream
    when = _utc_now() if now is None else now
    out.write(_format_ingest_tick(report, when) + "\n")
    out.flush()


@agent.command(name="ingest")
@click.option(
    "--record",
    "record_dir",
    type=click.Path(),
    default=None,
    help=(
        "Receipts directory to ingest (default: the site's receipts directory, "
        "$AMBIX_AGENT_BASE_DIR/agents/receipts, resolved by "
        "watch.default_record_dir through the site configuration; "
        "AMBIX_AGENT_BASE_DIR itself defaults to /work/projects/imas_gpu)."
    ),
)
@click.option(
    "--index",
    "index_path",
    type=click.Path(),
    default=None,
    help=(
        "Local index to write (default: AMBIX_WATCH_INDEX, then "
        "FLEET_RUNTIME_DIR/ambix/watch-index.sqlite3)."
    ),
)
@click.option(
    "--cadence",
    type=float,
    default=60.0,
    show_default=True,
    help="Seconds between ticks in the loop.",
)
@click.option(
    "--publish-every",
    type=click.FloatRange(min=0, min_open=True),
    default=300.0,
    show_default=True,
    help="Seconds between watch document publication attempts.",
)
@click.option(
    "--once",
    is_flag=True,
    help="Take one tick and exit rather than loop on the cadence.",
)
@click.option(
    "--retention/--no-retention",
    "retention",
    default=True,
    show_default=True,
    help=(
        "Retire raw receipts from the loop once a day, or keep the index alone "
        "with --no-retention."
    ),
)
@click.option(
    "--manifest-dir",
    type=click.Path(),
    default=None,
    help=(
        "Where a retirement pass writes its manifest (default: "
        "~/.local/state/ambix/retention)."
    ),
)
def ingest(
    record_dir: str | None,
    index_path: str | None,
    cadence: float,
    once: bool,
    publish_every: float = 300.0,
    retention: bool = True,
    manifest_dir: str | None = None,
) -> None:
    """Keep the telemetry index current from the recorded receipts.

    This is the one writer of the telemetry index: one writer, many readers. It
    scans the receipts directory, appends what is new from each source at its
    recorded offset, and ticks on its cadence -- so a reader such as
    ``agent watch`` is never the process that maintains the store it queries.
    The index is disposable and lives on node-local disk while the receipts
    it derives from live on shared storage.

    This is a standing loop, not a pass that exits: the fleet allocation's
    supervisor starts it and keeps it running, so the store stays current for a
    reader who has not run yet. It ends with the allocation and starts again
    when the allocation does.

    This loop also carries the scheduled retirement. Once a day it lists the
    raw receipts whose compactions prove them redundant, writes a manifest,
    deletes exactly the files that still match it, drops the retired sources
    from the index and vacuums it -- so the space a retired file held returns to
    the filesystem. A producer that wants the index alone passes
    ``--no-retention``.

    Every tick prints one line to stdout and flushes it, so the fleet service
    log shows the loop's own work is alive. The line is stamped with the UTC wall
    clock time the tick finished, to the second, and names the counts the tick
    discovered, read and skipped and what the index scanned, inserted, found
    duplicate or malformed, and read in bytes:

    \b
        2026-10-02T08:30:04Z ingest tick discovered=118 read=3 skipped=115
            scanned=3 inserted=240 duplicate=0 malformed=0 bytes=51234

    \b
    Run the standing loop on the default sixty-second cadence:
        imas-ambix agent ingest

    The ingest also publishes the watch document every five minutes, after a
    successful tick. A failed publication leaves the last document in place;
    the ingest continues and retries at the next publication interval.

    \b
    Take one tick and exit, against a specific record and index:
        imas-ambix agent ingest --once --record /path/to/receipts
    """
    from imas_ambix.agent import (
        index_placement,
        telemetry_ingest,
        telemetry_retention,
        watch_publish,
    )
    from imas_ambix.agent.telemetry_index import TelemetryIndex, discover
    from imas_ambix.agent.watch import default_record_dir

    resolved_record = (
        Path(record_dir).expanduser() if record_dir else default_record_dir()
    ).resolve()
    resolved_index = index_placement.resolve_index_path(index_path)
    if resolved_index is None:
        raise click.ClickException(
            "no local watch index: set AMBIX_WATCH_INDEX or FLEET_RUNTIME_DIR"
        )
    resolved_index = resolved_index.resolve()
    resolved_index.parent.mkdir(parents=True, exist_ok=True)
    for stale in index_placement.sweep_scratch(resolved_index):
        sys.stdout.write(f"index scratch removed {stale}\n")
        sys.stdout.flush()
    index_placement.restore_index(resolved_index)
    if (
        resolved_index.exists()
        and index_placement.index_requires_rebuild(resolved_index)
    ) or (not resolved_index.exists() and index_placement.snapshot_exists()):
        started = time.monotonic()
        descriptor, staged_name = tempfile.mkstemp(
            prefix=f".{resolved_index.name}.rebuild-", dir=resolved_index.parent
        )
        os.close(descriptor)
        staged = Path(staged_name)
        try:
            with TelemetryIndex(staged) as rebuilt:
                rebuilt.rebuild(discover(resolved_record))
            index_placement.install_index(staged, resolved_index)
        finally:
            staged.unlink(missing_ok=True)
        elapsed = time.monotonic() - started
        sys.stdout.write(f"index rebuild {resolved_index} duration={elapsed:.2f}s\n")
        sys.stdout.flush()
    index = TelemetryIndex(resolved_index)
    index_placement.enable_wal(index)
    snapshots = index_placement.SnapshotScheduler(resolved_index)
    last_attempted: float | None = None

    def _on_tick(report: TickReport) -> None:
        """Log the tick and schedule derived work from the captured index."""
        nonlocal last_attempted
        _emit_ingest_tick(report)
        snapshots.schedule()
        if (
            last_attempted is None
            or _publication_clock() - last_attempted >= publish_every
        ):
            line = watch_publish.one_iteration(
                watch_publish.default_output_path(),
                record_dir=resolved_record,
                index_path=resolved_index,
            )
            last_attempted = _publication_clock()
            sys.stdout.write(line + "\n")
            sys.stdout.flush()

    try:
        telemetry_ingest.run(
            index,
            resolved_record,
            cadence=cadence,
            iterations=1 if once else None,
            on_tick=_on_tick,
            retention=(
                telemetry_ingest.ScheduledRetention(
                    index,
                    resolved_record,
                    manifest_dir=(
                        Path(manifest_dir).expanduser()
                        if manifest_dir
                        else telemetry_retention.RETENTION_MANIFEST_DIR
                    ),
                )
                if retention
                else None
            ),
        )
    finally:
        snapshots.join()
        index.close()


@agent.command(name="recover-hours")
@click.option(
    "--snapshot",
    "snapshot_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help="An index snapshot to read hourly summaries from (plain or .zst).",
)
@click.option(
    "--index",
    "index_path",
    type=click.Path(),
    default=None,
    help=(
        "Local index to write (default: AMBIX_WATCH_INDEX, then "
        "FLEET_RUNTIME_DIR/ambix/watch-index.sqlite3)."
    ),
)
@click.option(
    "--identity",
    default=None,
    help="A short label recorded on the imported source, such as its digest.",
)
def recover_hours(
    snapshot_path: str, index_path: str | None, identity: str | None
) -> None:
    """Copy hourly summaries from an earlier index snapshot into this index.

    The snapshot is opened read-only and is never modified. A compressed
    snapshot is unpacked into this process's temporary directory, which is
    removed when the command exits, so a multi-gigabyte plain copy never lands
    beside the read-only artifact. The hours are recorded with the source they
    came from, and a rebuild of the receipts leaves them in place.
    """
    import json
    import shutil
    import tempfile

    from compression import zstd

    from imas_ambix.agent import index_placement
    from imas_ambix.agent.telemetry_index import TelemetryIndex

    resolved = index_placement.resolve_index_path(index_path)
    if resolved is None:
        raise click.ClickException(
            "no local watch index: set AMBIX_WATCH_INDEX or FLEET_RUNTIME_DIR"
        )
    resolved = resolved.resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    source = Path(snapshot_path)
    with tempfile.TemporaryDirectory(prefix="ambix-recover-") as scratch:
        plain = source
        if source.suffix == ".zst":
            plain = Path(scratch) / "snapshot.sqlite3"
            with zstd.open(source, "rb") as compressed, plain.open("wb") as out:
                shutil.copyfileobj(compressed, out, length=1024 * 1024)
        with TelemetryIndex(resolved) as index:
            result = index.import_recovered_hours(
                plain,
                identity=identity or source.name,
                source=str(source),
            )
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


@agent.command(name="retire-raw")
@click.option(
    "--record",
    "record_dir",
    type=click.Path(),
    default=None,
    help=(
        "Receipts directory to list (default: the site's receipts directory, "
        "$AMBIX_AGENT_BASE_DIR/agents/receipts, resolved by "
        "watch.default_record_dir through the site configuration; "
        "AMBIX_AGENT_BASE_DIR itself defaults to /work/projects/imas_gpu)."
    ),
)
@click.option(
    "--older-than-days",
    type=float,
    default=14.0,
    show_default=True,
    help="A raw file qualifies only where its last row is older than this.",
)
@click.option(
    "--apply",
    "apply_manifest",
    type=click.Path(),
    default=None,
    help=(
        "Delete exactly the files a previous listing's manifest names, after "
        "re-checking each. Without it, list and write a manifest."
    ),
)
@click.option(
    "--manifest-dir",
    type=click.Path(),
    default=None,
    help="Where a listing writes its manifest.",
)
def retire_raw(
    record_dir: str | None,
    older_than_days: float,
    apply_manifest: str | None,
    manifest_dir: str | None,
) -> None:
    """List raw serving receipts eligible for retirement, then delete that list.

    A raw receipt file is a candidate once its serve job has ended, its last row
    is old enough and its minute and hour compactions reproduce its own totals
    window by window. The default run lists every candidate and writes a
    manifest of the eligible ones; ``--apply`` deletes exactly that manifest's
    files, re-checking each file and its compactions are unchanged before it is
    removed. Only raw receipt files are ever removed: a compacted tier and a
    request log are never candidates.

    \b
    List against the local record and write a manifest:
        imas-ambix agent retire-raw

    \b
    Delete exactly a reviewed manifest's files:
        imas-ambix agent retire-raw --apply <manifest.json>
    """
    from imas_ambix.agent import telemetry_retention as retention
    from imas_ambix.agent.watch import default_record_dir

    if apply_manifest:
        report = retention.apply_manifest(Path(apply_manifest).expanduser())
        for path in report.removed:
            click.echo(f"removed {path}")
        for path, reason in report.skipped:
            click.echo(f"skipped {path}: {reason}")
        return

    resolved_record = (
        Path(record_dir).expanduser() if record_dir else default_record_dir()
    )
    result = retention.scan(resolved_record, older_than_days=older_than_days)
    click.echo(retention.render_listing(result), nl=False)
    manifest_kwargs = (
        {"manifest_dir": Path(manifest_dir).expanduser()} if manifest_dir else {}
    )
    manifest = retention.write_manifest(result, **manifest_kwargs)
    click.echo(str(manifest))


def _render_report(report: BenchReport, model: str, repeat: int = 1) -> None:
    """Render benchmark results as rich tables to the console."""
    from rich.table import Table as RichTable

    grouped: dict[str, list] = {}
    for r in report.results:
        grouped.setdefault(r.category, []).append(r)

    for cat, results in grouped.items():
        if cat == "concurrency":
            _render_concurrency(results, repeat)
            continue

        table = RichTable(title=f"{cat.title()}")
        table.add_column("Test", style="cyan")
        table.add_column("Status")
        table.add_column("Prompt", justify="right")
        table.add_column("Comp", justify="right")
        table.add_column("Time (s)", justify="right")
        table.add_column("Decode TPS", justify="right", style="bold green")
        table.add_column("TTFT (ms)", justify="right")
        table.add_column("Notes")

        for r in results:
            status_str = _status_icon(r.status)
            notes = r.error or r.metadata.get("note", "")
            tps = f"{r.decode_tps:.1f}" if r.decode_tps > 0 else "—"
            ttft = r.time_to_first_token_s
            ttft_s = f"{ttft * 1000:.0f}" if ttft > 0 else "—"
            note_s = (notes[:60] + "…") if len(notes) > 60 else notes
            rep_tag = f" #{r.repeat_index}" if repeat > 1 else ""
            table.add_row(
                f"{r.test_name}{rep_tag}",
                status_str,
                str(r.prompt_tokens),
                str(r.completion_tokens),
                f"{r.total_time_s:.2f}",
                tps,
                ttft_s,
                note_s,
            )
        console.print(table)
        console.print()

    # Summary
    summary = report.summary()
    if summary:
        stbl = RichTable(title=f"Summary — {model}")
        stbl.add_column("Category", style="cyan")
        stbl.add_column("Passed", justify="right")
        stbl.add_column("Failed", justify="right")
        stbl.add_column("Skipped", justify="right")
        stbl.add_column("Avg TPS", justify="right", style="bold green")
        stbl.add_column("Avg TTFT (ms)", justify="right")
        stbl.add_column("p95 TTFT (ms)", justify="right")

        for cat, stats in summary.items():
            p95 = report.percentiles(cat, "time_to_first_token_s")
            stbl.add_row(
                cat,
                str(stats["passed"]),
                str(stats["failed"]),
                str(stats["skipped"]),
                str(stats["avg_decode_tps"]),
                str(stats["avg_ttft_ms"]),
                f"{p95['p95'] * 1000:.0f}" if p95["p95"] > 0 else "—",
            )
        console.print(stbl)


def _status_icon(status: str) -> str:
    return {
        "passed": "[green]✓[/]",
        "failed": "[red]✗[/]",
        "skipped": "[yellow]⊘[/]",
        "error": "[red]E[/]",
    }.get(status, status)


def _render_concurrency(results: list, repeat: int) -> None:
    """Render concurrency results with aggregate TPS scaling."""
    from rich.table import Table as RichTable

    # Group by concurrency level
    levels: dict[str, list] = {}
    for r in results:
        levels.setdefault(r.test_name, []).append(r)

    # Per-worker detail table
    table = RichTable(title="Concurrency")
    table.add_column("Workers", style="cyan", justify="right")
    table.add_column("Status")
    table.add_column("Per-Stream TPS", justify="right", style="bold green")
    table.add_column("Aggregate TPS", justify="right", style="bold magenta")
    table.add_column("Wall Time (s)", justify="right")
    table.add_column("TTFT (ms)", justify="right")

    for _test_name, level_results in levels.items():
        n_workers = level_results[0].metadata.get("n_workers", "?")
        ok = [r for r in level_results if r.ok]
        tps_vals = [r.decode_tps for r in ok if r.decode_tps > 0]
        avg_tps = sum(tps_vals) / len(tps_vals) if tps_vals else 0
        agg_tps = level_results[0].metadata.get("aggregate_tps", 0)
        wall = level_results[0].metadata.get("wall_time", 0)
        ttft_vals = [r.time_to_first_token_s for r in ok if r.time_to_first_token_s > 0]
        avg_ttft = sum(ttft_vals) / len(ttft_vals) * 1000 if ttft_vals else 0
        all_ok = all(r.ok for r in level_results)
        table.add_row(
            str(n_workers),
            _status_icon("passed" if all_ok else "failed"),
            f"{avg_tps:.1f}",
            f"{agg_tps:.1f}",
            f"{wall:.2f}",
            f"{avg_ttft:.0f}",
        )

    console.print(table)
    console.print()


@agent.command(name="bench-compare")
@click.argument("paths", nargs=-1, type=click.Path(exists=True, dir_okay=False))
@click.option(
    "--model",
    default=None,
    help="Restrict discovery to saved runs whose model name contains this text.",
)
@click.option(
    "--last",
    type=int,
    default=None,
    help="Compare the N most recent saved runs (default 2 when no PATHS given).",
)
@click.option(
    "--dir",
    "directory",
    type=click.Path(file_okay=False),
    default=None,
    help="Directory of saved runs (default: ~/.local/share/ambix/bench).",
)
def bench_compare(
    paths: tuple[str, ...],
    model: str | None,
    last: int | None,
    directory: str | None,
) -> None:
    """Compare saved benchmark runs, or summarise a single run.

    \b
    Two most recent runs:              imas-ambix agent bench-compare
    Two most recent for one model:     imas-ambix agent bench-compare --model glm
    Specific runs:                     imas-ambix agent bench-compare a.json b.json

    A run only compares meaningfully when it carries provenance (serving
    configuration and engine version); runs saved before provenance capture
    show their configuration as unknown rather than a guessed value.
    """
    from imas_ambix.agent.bench_report import (
        BenchReportError,
        compare_runs,
        discover_reports,
        load_report,
        render_comparison,
        render_run,
    )

    try:
        if paths:
            selected = [Path(p) for p in paths]
        else:
            selected = discover_reports(
                directory=directory, model=model, limit=last or 2
            )
        if not selected:
            raise click.ClickException(
                "No saved benchmark runs found. Run 'imas-ambix agent bench' first."
            )
        reports = [load_report(p) for p in selected]
    except BenchReportError as exc:
        raise click.ClickException(str(exc)) from exc

    for path in selected:
        console.print(f"[dim]{path}[/]")

    if len(reports) == 1:
        render_run(reports[0])
        return
    render_comparison(compare_runs(reports))


def _running_serve_gpus(slug: str, site: SiteConfig) -> tuple[int | None, str | None]:
    """Return ``(gpu_count, job_id)`` for *slug*'s RUNNING serve job.

    A profile describes a default deployment, but a card count is chosen at
    launch, so the profile alone cannot say which variant is answering. Ask the
    scheduler what is actually running instead of assuming the default, or a
    benchmark of one deployment gets attributed to another.
    """
    user = os.environ.get("USER") or getpass.getuser()
    result = subprocess.run(
        ["squeue", "-h", "-u", user, "-A", site.account, "-o", "%i|%j|%T|%b"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None, None
    for line in result.stdout.strip().splitlines():
        parts = line.split("|")
        if len(parts) < 4 or parts[1].strip() != slug or parts[2].strip() != "RUNNING":
            continue
        # %b renders the generic-resource request, e.g. "gres/gpu:4".
        tail = parts[3].strip().rsplit(":", maxsplit=1)[-1]
        return (int(tail) if tail.isdigit() else None), parts[0].strip()
    return None, None


def _engine_pyproject(engine: str) -> str:
    """Return the bundled pyproject.toml content for *engine*."""
    from importlib import resources

    pkg = resources.files("imas_ambix.agent.envs") / engine / "pyproject.toml"
    return pkg.read_text(encoding="utf-8")


def _engine_python_version(engine: str) -> str:
    """Return the Python minor version an engine environment declares.

    The setup job must build the venv against the interpreter the engine's own
    ``requires-python`` names. Pinning a literal version here instead meant the
    declaration and the build could disagree silently -- raising the floor in
    the pyproject changed nothing, because the sync still asked for the old
    interpreter.
    """
    import re

    source = _engine_pyproject(engine)
    match = re.search(r'requires-python\s*=\s*"[^"]*?>=\s*(\d+\.\d+)', source)
    if not match:
        raise click.ClickException(
            f"engine {engine!r} declares no parsable requires-python floor"
        )
    return match.group(1)


def _metadata_version_command(package: str, label: str, *, ok: bool = False) -> str:
    """Return a shell command that reports installed package metadata."""
    values = f"{label!r}, m.version({package!r})"
    if ok:
        values += ", 'OK'"
    code = f"import importlib.metadata as m; print({values})"
    return f'"$PYTHON" -c {shlex.quote(code)}'


def _engine_runtime_check_script(
    engine: str,
    site: SiteConfig,
    dependency_job_id: str,
    expected_identity: str,
) -> str:
    """Return a serving-node check for a completed network install.

    The engine environment is written from a network-enabled compute node but
    consumed on the GPU node.  Checking it in the producer allocation cannot
    establish that the serving mount resolves the same directory entries, so
    this dependent job verifies the consumer-visible path after the producer
    has exited.
    """
    from imas_ambix.agent.slurm import slurm_log_path

    python = site.python_path(engine)
    python_q = shlex.quote(str(python))
    identity_file_q = shlex.quote(str(site.env_dir(engine) / ".ambix-setup-identity"))
    expected_identity_q = shlex.quote(expected_identity)
    log_path = slurm_log_path(f"ambix-runtime-check-{engine}-%j.log")
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=ambix-runtime-check-{engine}",
        f"#SBATCH --partition={site.partition}",
    ]
    if site.reservation:
        lines.append(f"#SBATCH --reservation={site.reservation}")
    lines += [
        f"#SBATCH --account={site.account}",
        f"#SBATCH --dependency=afterok:{dependency_job_id}",
        # Without this a failed install leaves the verification pending on an
        # unsatisfiable dependency forever, where it reads to an operator as a
        # hung job rather than as a consequence. Observed twice.
        "#SBATCH --kill-on-invalid-dep=yes",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=1",
        "#SBATCH --mem=1G",
        "#SBATCH --time=00:10:00",
        f"#SBATCH --output={log_path}",
        "",
        "set -euo pipefail",
        "export TMPDIR=/tmp",
        "",
        f"PYTHON={python_q}",
        f"IDENTITY_FILE={identity_file_q}",
        f"EXPECTED_SETUP_IDENTITY={expected_identity_q}",
        'if [ ! -x "$PYTHON" ]; then',
        '    echo "ERROR: runtime node cannot execute $PYTHON" >&2',
        '    echo "The network install is not durable on the serving filesystem." >&2',
        "    exit 1",
        "fi",
        "",
        'if [ ! -r "$IDENTITY_FILE" ]; then',
        '    echo "ERROR: runtime node cannot read $IDENTITY_FILE" >&2',
        "    exit 1",
        "fi",
        'ACTUAL_SETUP_IDENTITY=$(cat "$IDENTITY_FILE")',
        'if [ "$ACTUAL_SETUP_IDENTITY" != "$EXPECTED_SETUP_IDENTITY" ]; then',
        (
            '    echo "ERROR: serving environment does not match '
            'the completed network install" >&2'
        ),
        "    exit 1",
        "fi",
        "",
        'stat -Lc "interpreter=%n device=%d inode=%i size=%s" "$PYTHON"',
        '"$PYTHON" --version',
    ]

    if engine == "vllm":
        lines += [
            _metadata_version_command("vllm", "vLLM", ok=True),
            _metadata_version_command("torch", "PyTorch"),
            _metadata_version_command("transformers", "transformers"),
        ]
    elif engine == "sglang":
        lines += [
            _metadata_version_command("sglang", "SGLang", ok=True),
            _metadata_version_command("torch", "PyTorch"),
        ]

    lines += ["", 'echo "=== Runtime verification complete ==="', ""]
    return "\n".join(lines)


def _gate_document_path(site: SiteConfig, gate_file: str | None = None) -> Path:
    """The admission gate file the running router reads live.

    Resolved through the router's own resolver so the CLI and the router never
    disagree about which file is in force: the first source that names one is
    the command-line path, then ``AMBIX_ROUTER_GATE_PATH``, then the site
    control path (``SiteConfig.gate_control_path``, default
    ``<base_dir>/agents/control/router-gate.json``), then
    the lane document's sibling. The router publishes the resolved path in
    ``lane.json`` beside the gate snapshot, so a reader can always see which
    file the running process took control from.
    """
    from imas_ambix.agent.router import resolve_gate_path

    lane_document = Path(site.endpoint_document).with_name("lane.json")
    resolved = resolve_gate_path(Path(gate_file) if gate_file else None, lane_document)
    assert resolved is not None  # the lane document branch always resolves
    return resolved


def _read_gate_document(path: Path) -> dict[str, object]:
    """Read the gate file's keys, treating an absent file as an empty gate.

    Every key the operator has not set is preserved on write, so writing the
    pause does not drop a width or a wait bound a launch put there.
    """
    import json

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _gate_copy_payload(path)
    except (OSError, json.JSONDecodeError) as error:
        raise click.ClickException(f"{path} could not be read: {error}") from error
    if not isinstance(payload, dict):
        raise click.ClickException(f"{path} does not hold a JSON object")
    return payload


def _gate_copy_path(path: Path) -> Path | None:
    """Where the site gate file's copy is kept, or ``None`` for any other file.

    The gate file sits in a group-writable directory beside the data it
    governs, so a removal aimed at that data takes the operator's setting with
    it and the router falls back to its default. The copy lives under the
    operator's own state directory, which nothing that cleans shared storage
    reaches. Only the site's own control file is copied: a gate file named on
    the command line or by the environment is a caller's own experiment and
    leaves no trace outside the path it named.
    """
    from imas_ambix.agent.profile import _default_gate_control_path

    site_path = Path(_default_gate_control_path(SiteConfig.from_env().base_dir))
    if path.resolve() != site_path.resolve():
        return None
    state_home = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local/state")
    return Path(state_home) / "ambix" / "control" / path.name


def _gate_copy_payload(path: Path) -> dict[str, object]:
    """The last written settings of a gate file that is now missing.

    A missing site gate file with a copy is a lost file, not a gate nobody ever
    set, so the next write starts from the copy and restores the wait bound and
    the pause beside whatever key it changes. The stamp is dropped because the
    write that follows stamps itself.
    """
    import json

    copy = _gate_copy_path(path)
    if copy is None:
        return {}
    try:
        payload = json.loads(copy.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    console.print(
        f"{path} is missing; starting from its copy at {copy}",
        markup=False,
        highlight=False,
    )
    return {k: v for k, v in payload.items() if k not in ("set_by", "set_at")}


def _write_gate_document(path: Path, payload: dict[str, object]) -> None:
    """Replace the gate file atomically, stamping who wrote it and when.

    A group-writable control file stays auditable only if every write says whose
    it was, so the write itself stamps the invoking user and the UTC time rather
    than trusting each command to remember. The write is a write-then-rename so a
    router polling mid-write reads either the old file or the new one and never a
    partial one.
    """
    import json
    from datetime import UTC, datetime

    payload["set_by"] = getpass.getuser()
    payload["set_at"] = datetime.now(UTC).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".tmp")
    text = json.dumps(payload, indent=2, sort_keys=True)
    scratch.write_text(text, encoding="utf-8")
    scratch.replace(path)
    copy = _gate_copy_path(path)
    if copy is not None:
        # The copy is what a later write restores from; failing to take it
        # must not undo a gate change the router has already read.
        try:
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_text(text, encoding="utf-8")
        except OSError as error:
            console.print(
                f"gate copy not written to {copy}: {error}",
                markup=False,
                highlight=False,
            )


def _pause_gate(
    path: Path,
    reason: str,
    *,
    cut: bool = False,
    cut_form: str | None = None,
) -> dict[str, object]:
    """Write the pause and its optional in-flight request cut."""
    if cut_form is not None and not cut:
        raise click.UsageError("--cut-form requires --cut")
    payload = _read_gate_document(path)
    payload["paused"] = True
    payload["reason"] = reason
    if cut:
        from imas_ambix.agent.router import DEFAULT_GATE_CUT_FORM

        payload["cut"] = True
        payload["cut_form"] = cut_form or DEFAULT_GATE_CUT_FORM
    else:
        payload.pop("cut", None)
        payload.pop("cut_form", None)
    _write_gate_document(path, payload)
    return payload


def _resume_gate(path: Path) -> dict[str, object]:
    """Clear the pause and its request cut from the gate file."""
    payload = _read_gate_document(path)
    payload["paused"] = False
    payload.pop("reason", None)
    payload.pop("cut", None)
    payload.pop("cut_form", None)
    _write_gate_document(path, payload)
    return payload


def _print_lane_counts(site: SiteConfig) -> None:
    """Print the lane's running and waiting counts beside the router's own.

    The counts are read from the published lane document rather than from a
    live probe, so the command reports what every other reader sees. An
    unreadable document is reported as unknown rather than raised: the pause
    write matters more than the reading, and a lane that is refusing work is
    exactly the moment its counters may be unavailable.
    """
    import json

    document_path = Path(site.endpoint_document).with_name("lane.json")
    running: object = "unknown"
    waiting: object = "unknown"
    in_flight: object = "unknown"
    gate_waiting: object = "unknown"
    try:
        payload = json.loads(document_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict):
        running = payload.get("running", "unknown")
        waiting = payload.get("waiting", "unknown")
        gate = payload.get("router_generation_gate")
        if isinstance(gate, dict):
            in_flight = gate.get("in_flight", "unknown")
            gate_waiting = gate.get("waiting", "unknown")
    console.print(
        f"lane running={running} waiting={waiting} "
        f"(router gate in_flight={in_flight} waiting={gate_waiting})",
        markup=False,
        highlight=False,
    )


@agent.command()
@click.option(
    "--reason",
    required=True,
    help="Why the lane is paused; published beside the pause in lane.json.",
)
@click.option(
    "--cut",
    is_flag=True,
    help=(
        "End the generations already in flight instead of waiting for the "
        "longest turn to finish; a cut is honoured only while the pause holds."
    ),
)
@click.option(
    "--cut-form",
    # Written out rather than read from the router: this option is built when
    # the module is imported, so naming the router's tuple here would import
    # the router for every CLI invocation, including ones that never touch the
    # gate. A test pins this tuple equal to the router's own forms.
    type=click.Choice(("close", "error")),
    default=None,
    help=(
        "How a cut answers the client stream: 'close' drops the connection "
        "with no terminal chunk and 'error' writes an overloaded_error frame. "
        "Only meaningful with --cut."
    ),
)
@click.option(
    "--gate-file",
    type=click.Path(),
    default=None,
    help=(
        "Gate control file to write. The resolver takes the first source that "
        "names one: this option, then AMBIX_ROUTER_GATE_PATH, then the site "
        "control path (SiteConfig.gate_control_path, default "
        "<base_dir>/agents/control/router-gate.json), then the lane document's sibling."
    ),
)
def pause(reason: str, cut: bool, cut_form: str | None, gate_file: str | None) -> None:
    """Stop the router admitting new generation while in-flight work finishes.

    The pause is written to the gate file the running router reads live, so it
    needs no restart and no message to any coordinator. Requests already in
    flight run to completion; new ones wait in the gate's FIFO and, past the
    configured wait, receive the usual overload response. The reason is
    required because a pause has to be readable as a stated decision rather
    than inferred from a lane that happens to look quiet.

    With ``--cut`` the pause also declares that cutting, which the router
    discovers by polling the same file: a generation already streaming is ended
    rather than left to run out, so a cycle that must not wait on a long turn
    does not have to. ``cut`` is written beside ``paused`` because the router
    honours it only while ``paused`` also holds, and because a router restart
    must find the declaration after the fact. The default form, ``close``,
    drops the client connection so the client retries as a streaming request;
    ``error`` writes an explicit ``overloaded_error`` frame. A pause without
    ``--cut`` withdraws any cut an earlier pause left declared, so a re-pause
    never inherits a cut it did not ask for.
    """
    site = SiteConfig.from_env()
    path = _gate_document_path(site, gate_file)
    payload = _pause_gate(path, reason, cut=cut, cut_form=cut_form)
    console.print(f"paused {path}", markup=False, highlight=False)
    if cut:
        console.print(
            f"cut in flight (form {payload['cut_form']})",
            markup=False,
            highlight=False,
        )
    _print_lane_counts(site)


@agent.command()
@click.option(
    "--gate-file",
    type=click.Path(),
    default=None,
    help=(
        "Gate control file to write. The resolver takes the first source that "
        "names one: this option, then AMBIX_ROUTER_GATE_PATH, then the site "
        "control path (SiteConfig.gate_control_path, default "
        "<base_dir>/agents/control/router-gate.json), then the lane document's sibling."
    ),
)
def resume(gate_file: str | None) -> None:
    """Clear the gate's pause and admit the requests it held, in arrival order.

    Clearing the pause clears the cut with it: the cut is a property of the
    pause, so leaving it behind would end each relay at the moment the gate
    admitted it.
    """
    site = SiteConfig.from_env()
    path = _gate_document_path(site, gate_file)
    _resume_gate(path)
    console.print("resumed", markup=False, highlight=False)
    _print_lane_counts(site)


@agent.command()
@click.argument("width", type=str)
@click.option(
    "--gate-file",
    type=click.Path(),
    default=None,
    help=(
        "Gate control file to write. The resolver takes the first source that "
        "names one: this option, then AMBIX_ROUTER_GATE_PATH, then the site "
        "control path (SiteConfig.gate_control_path, default "
        "<base_dir>/agents/control/router-gate.json), then the lane document's sibling."
    ),
)
def width(width: str, gate_file: str | None) -> None:
    """Set the gate's admission width without a router restart.

    ``width`` is either an integer, or ``auto`` to let the router size the
    width itself. The value is written to the gate file the running router
    reads live, so it takes effect on the router's next refresh -- at most one
    second -- and needs no restart and no message to any coordinator. Zero
    admits nobody, which is the same effect as a pause without calling it one.
    """
    from imas_ambix.agent.router import GATE_AUTO_WIDTH

    value: object
    if width.strip().casefold() == GATE_AUTO_WIDTH:
        value = GATE_AUTO_WIDTH
    else:
        try:
            value = int(width)
        except ValueError:
            raise click.BadParameter(
                f"{width!r} is neither an integer nor {GATE_AUTO_WIDTH!r}"
            ) from None
        if value < 0:
            raise click.BadParameter("width must not be negative")
    site = SiteConfig.from_env()
    path = _gate_document_path(site, gate_file)
    payload = _read_gate_document(path)
    payload["width"] = value
    _write_gate_document(path, payload)
    console.print(f"width {value} -> {path}", markup=False, highlight=False)
    _print_lane_counts(site)


def _write_engine_record(
    engine: str,
    site: SiteConfig,
    destination: Path | None,
) -> None:
    """Take the record of the engine environment as it stands and write it.

    The directory is resolved through ``SiteConfig``, so the record describes
    the environment the serve path will consume rather than one this module
    found on its own.
    """
    from imas_ambix.agent.envs.record import record_file, snapshot, write_record

    python = site.python_path(engine)
    if not python.is_file():
        raise click.ClickException(
            f"Engine environment for {engine!r} is not provisioned: "
            f"no interpreter at {python}.\n"
            f"  Provision it with: imas-ambix agent setup {engine}"
        )
    target = destination or record_file(engine)
    data = snapshot(engine, site.venv_path(engine))
    try:
        write_record(target, data)
    except OSError as exc:
        raise click.ClickException(
            f"Could not write the record to {target}: {exc}.\n"
            f"  Pass --record-path to write it elsewhere and commit it there."
        ) from exc
    console.print(
        f"Recorded {len(data['packages'])} installed distributions from "
        f"{site.venv_path(engine)}.",
        markup=False,
    )
    console.print(f"  Record: {target}  (commit it)", markup=False)


@agent.command()
@click.argument("engine", type=click.Choice(ENGINE_TYPES))
@click.option(
    "--dry-run",
    is_flag=True,
    help="Print the SLURM setup script instead of submitting it.",
)
@click.option(
    "--record",
    "record",
    is_flag=True,
    help="Write the committed record of the existing environment, taken from "
    "the environment as it stands, instead of provisioning one.",
)
@click.option(
    "--record-path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Where --record writes, when it should not write the bundled record.",
)
def setup(
    engine: str,
    dry_run: bool,
    record: bool,
    record_path: Path | None,
) -> None:
    """Create or sync the uv-managed venv for an engine.

    Copies the engine's pyproject.toml to its per-user environment directory
    and runs ``uv sync`` via a SLURM job on a network-enabled partition.
    """
    site = SiteConfig.from_env()
    env_dir = site.env_dir(engine)
    if record:
        _write_engine_record(engine, site, record_path)
        return
    pyproject_content = _engine_pyproject(engine)
    setup_identity = secrets.token_hex(16)

    from imas_ambix.agent.slurm import slurm_log_path, submit_script

    env_dir_q = shlex.quote(str(env_dir))
    setup_log_path = slurm_log_path(f"ambix-setup-{engine}-%j.log")
    lines = [
        "#!/bin/bash",
        f"#SBATCH --job-name=ambix-setup-{engine}",
        f"#SBATCH --partition={site.download_partition}",
        f"#SBATCH --account={site.account}",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=4",
        "#SBATCH --mem=16G",
        "#SBATCH --time=01:00:00",
        f"#SBATCH --output={setup_log_path}",
        "",
        "set -euo pipefail",
        "",
        "# uv's hardlink mode silently fails on cross-filesystem GPFS mounts,",
        "# leaving nvidia lib directories empty. Force full copies.",
        "export UV_LINK_MODE=copy",
        "",
        f"ENV_DIR={env_dir_q}",
        'mkdir -p "$ENV_DIR"',
        'cd "$ENV_DIR"',
        "",
        f"SETUP_IDENTITY={setup_identity}",
        f"MIN_FREE_KIB=$(({site.engine_env_min_free_gb} * 1024 * 1024))",
        "AVAILABLE_KIB=$(df -Pk \"$ENV_DIR\" | awk 'NR == 2 {print $4}')",
        'case "$AVAILABLE_KIB" in',
        (
            '    ""|*[!0-9]*) echo "ERROR: could not measure free space '
            'for $ENV_DIR" >&2; exit 1 ;;'
        ),
        "esac",
        'if [ "$AVAILABLE_KIB" -lt "$MIN_FREE_KIB" ]; then',
        (
            '    echo "ERROR: $ENV_DIR has $AVAILABLE_KIB KiB free; '
            '$MIN_FREE_KIB KiB required" >&2'
        ),
        "    exit 1",
        "fi",
        'echo "Capacity preflight: $AVAILABLE_KIB KiB free"',
        "",
        "# Write pyproject.toml from bundled package data",
        "cat > pyproject.toml << 'PYPROJECT_EOF'",
        pyproject_content.rstrip(),
        "PYPROJECT_EOF",
        "",
        "# Ensure uv is available",
        "if ! command -v uv &>/dev/null; then",
        (
            '    echo "ERROR: uv not found. Install with: '
            'curl -LsSf https://astral.sh/uv/install.sh | sh"'
        ),
        "    exit 1",
        "fi",
        "",
        f'echo "=== Setting up {engine} environment in $ENV_DIR ==="',
        "",
        "# Remove stale lockfile so uv regenerates it from current pyproject.toml",
        "rm -f uv.lock",
        "",
    ]

    # vLLM ships a linux x86_64 wheel whose manylinux tag may exceed SDCC's
    # glibc 2.34. vLLM 0.23.0+ targets manylinux_2_28 (glibc 2.28 ≤ 2.34 — runs
    # natively, no rename); older wheels (≤0.20.x) targeted manylinux_2_35
    # (glibc 2.35 > 2.34 — needs the tag renamed down to 2_17 to install).
    # Wheelhouse cache key is the resolved vLLM version, so a version bump in
    # pyproject re-downloads instead of reusing a stale wheel.
    if engine == "vllm":
        lines += [
            "mkdir -p wheelhouse",
            "# Resolve the latest vLLM linux x86_64 wheel via the PyPI JSON API",
            "# (URL, filename, and the manylinux glibc minor it targets).",
            '    read VLLM_URL VLLM_WHEEL VLLM_GLIBC < <(python3 -c "',
            "import urllib.request, json, re",
            "resp = urllib.request.urlopen('https://pypi.org/pypi/vllm/json')",
            "data = json.loads(resp.read())",
            "for u in data['urls']:",
            "    fn = u['filename']",
            "    m = re.search(r'manylinux_2_(\\d+)_x86_64', fn)",
            "    if m and fn.endswith('.whl'):",
            "        print(u['url'], fn, m.group(1)); break",
            '")',
            '    if [ -z "${VLLM_WHEEL:-}" ]; then',
            (
                '        echo "ERROR: could not resolve a vLLM linux x86_64 '
                'wheel from PyPI"; exit 1'
            ),
            "    fi",
            "    # Wheel that uv will install — renamed to manylinux_2_17 only when",
            "    # the source tag (glibc minor) is newer than SDCC's glibc 2.34.",
            '    if [ "$VLLM_GLIBC" -gt 34 ]; then',
            (
                '        WHEEL_FINAL=$(echo "$VLLM_WHEEL" | '
                'sed "s/manylinux_2_${VLLM_GLIBC}/manylinux_2_17/")'
            ),
            "    else",
            '        WHEEL_FINAL="$VLLM_WHEEL"',
            "    fi",
            '    if [ ! -f "wheelhouse/$WHEEL_FINAL" ]; then',
            (
                '        echo "Downloading vLLM wheel $VLLM_WHEEL '
                '(glibc 2.$VLLM_GLIBC target)..."'
            ),
            '        curl -fSL "$VLLM_URL" -o "wheelhouse/$VLLM_WHEEL"',
            '        if [ "$WHEEL_FINAL" != "$VLLM_WHEEL" ]; then',
            '            mv "wheelhouse/$VLLM_WHEEL" "wheelhouse/$WHEEL_FINAL"',
            '            echo "Renamed manylinux tag → $WHEEL_FINAL"',
            "        fi",
            "    else",
            '        echo "Reusing cached wheelhouse/$WHEEL_FINAL"',
            "    fi",
            "    # Drop other cached vLLM wheels so the install glob is unambiguous.",
            (
                '    find wheelhouse -maxdepth 1 -name "vllm-*.whl" '
                '! -name "$WHEEL_FINAL" -delete'
            ),
            "",
        ]

    version = _engine_python_version(engine)
    lines += [
        "# Resolve BEFORE touching the environment. `uv sync` recreates .venv",
        "# and only then resolves, so a dependency failure destroys a working",
        "# environment on its way to reporting itself -- measured: a Python",
        "# bump that could never resolve left an empty venv where a serving",
        "# one had been, and the endpoint's registry steps broke with it.",
        "# `uv lock` answers the same question and touches no environment.",
        f"if ! uv lock --python {version} 2>&1 | tail -40; then",
        '    echo "ERROR: dependencies do not resolve for this engine at'
        f' Python {version}." >&2',
        '    echo "The existing environment has NOT been modified." >&2',
        "    exit 1",
        "fi",
        "",
        "# uv sync creates/updates .venv and installs all dependencies",
        f"uv sync --python {version} -v 2>&1 | tail -50",
    ]

    # vLLM: install the renamed wheel into the synced venv
    if engine == "vllm":
        lines += [
            "",
            'echo "Installing vLLM from local wheelhouse..."',
            "# --no-deps: all dependencies already installed by uv sync above",
            (
                "uv pip install --no-deps --python .venv/bin/python "
                "wheelhouse/vllm-*x86_64.whl"
            ),
        ]

    lines += [
        "",
        'echo ""',
        'echo "=== Verifying installation ==="',
        'PYTHON="$ENV_DIR/.venv/bin/python"',
        '"$PYTHON" --version',
    ]

    # Engine-specific smoke tests (version check via metadata — no CUDA needed)
    if engine == "vllm":
        lines += [
            _metadata_version_command("vllm", "vLLM", ok=True),
            _metadata_version_command("torch", "PyTorch"),
            _metadata_version_command("transformers", "transformers"),
        ]
    elif engine == "sglang":
        lines += [
            _metadata_version_command("sglang", "SGLang", ok=True),
            _metadata_version_command("torch", "PyTorch"),
        ]

    lines.append("")
    lines.append('IDENTITY_FILE="$ENV_DIR/.ambix-setup-identity"')
    lines.append('printf \'%s\\n\' "$SETUP_IDENTITY" > "$IDENTITY_FILE"')
    lines.append('sync "$IDENTITY_FILE"')
    lines.append(
        "ENV_SIZE_BYTES=$(du -s --block-size=1 \"$ENV_DIR\" | awk '{print $1}')"
    )
    lines.append('case "$ENV_SIZE_BYTES" in')
    lines.append(
        '    ""|*[!0-9]*|0) echo "ERROR: could not measure installed '
        'environment" >&2; exit 1 ;;'
    )
    lines.append("esac")
    lines.append('echo "Installed environment size: $ENV_SIZE_BYTES bytes"')
    lines.append("")
    lines.append('echo "=== Network installation complete ==="')
    lines.append('echo "The dependent serving-node verification must pass before use."')
    lines.append("")

    script = "\n".join(lines)

    if dry_run:
        console.print(script, markup=False, highlight=False, soft_wrap=True)
        console.print(
            _engine_runtime_check_script(engine, site, "SETUP_JOB_ID", setup_identity),
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
        return

    try:
        slurm_log_path("", ensure_directory=True)
        job_id = submit_script(script)
    except (OSError, RuntimeError) as exc:
        raise click.ClickException(str(exc)) from exc
    runtime_check_script = _engine_runtime_check_script(
        engine, site, job_id, setup_identity
    )
    try:
        slurm_log_path("", ensure_directory=True)
        runtime_check_job_id = submit_script(runtime_check_script)
    except (OSError, RuntimeError) as exc:
        raise click.ClickException(
            f"Network install job {job_id} was submitted, but its serving-node "
            f"verification could not be scheduled: {exc}. The environment is not ready."
        ) from exc
    console.print(
        f"Submitted network install job [bold]{job_id}[/] for [cyan]{engine}[/]."
    )
    console.print(
        f"Submitted dependent runtime verification job [bold]{runtime_check_job_id}[/]."
    )
    console.print(
        f"Environment is not ready until runtime verification job "
        f"{runtime_check_job_id} passes."
    )
    console.print(f"  Environment: {env_dir}")
    console.print(f"  Monitor: squeue -j {job_id},{runtime_check_job_id}")
    setup_log = slurm_log_path(f"ambix-setup-{engine}-{job_id}.log")
    runtime_log = slurm_log_path(
        f"ambix-runtime-check-{engine}-{runtime_check_job_id}.log"
    )
    console.print(f"  Logs: {setup_log}, {runtime_log}")
