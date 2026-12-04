"""SLURM script generation helpers for ``imas-ambix agent``."""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING

from imas_ambix.agent.vllm_catalog import validate_catalog_metadata

if TYPE_CHECKING:
    from collections.abc import Callable

    from imas_ambix.agent.profile import ModelProfile, SiteConfig, SiteServerConfig

# Drain-forensics sidecar (scripts/slurm/drain_sidecar.sh): a SIGTERM-immune
# per-second sampler injected into every long-running GPU job. Resolved at
# generation time to an absolute GPFS path so it is valid on the compute node.
_DRAIN_SIDECAR = (
    Path(__file__).resolve().parents[2] / "scripts" / "slurm" / "drain_sidecar.sh"
)

# SLURM reads --time=0 as no limit. The router and the telemetry-ingest
# service are standing services that every session depends on; a finite limit
# ends them on a schedule nobody is watching.
_SUPPORTING_SERVICE_TIME_LIMIT = "0"

# The accelerator family a serve records when its site declares none, which is
# the case for a site configured only by the flat fields: those name a host, a
# partition, the account and the reservation, and nothing about the cards. It
# is the site's engine-side statement of the hardware its serves land on, not a
# declaration about a server: the endpoints document publishes a server's
# family only where the site declares one, and reads null otherwise. A serve
# whose placement declares a family records that instead, so a second server of
# another family does not register as this one.
_SITE_ENGINE_ACCELERATOR_FAMILY = "H200"

_MODEL_DIR_TOKEN = "__AMBIX_MODEL_DIR__"
_REVISION_TOKEN = "__AMBIX_REVISION__"
_PORT_TOKEN = "__AMBIX_PORT__"
_CATALOG_MIDDLEWARE = "imas_ambix.agent.vllm_catalog.GlobalModelCatalogMiddleware"
_THINK_MARKER_MIDDLEWARE = (
    "imas_ambix.agent.vllm_think_marker.OrphanThinkMarkerMiddleware"
)

# Python one-liner that calls posix_fadvise(FADV_DONTNEED) on all
# safetensor files in a directory, advising the kernel to drop their
# file-backed pages from the page cache.  Used as a post-load safety
# net to release any residual mmap'd pages.
_FADVISE_DROP_CODE = (
    "import os, sys\n"
    "d = sys.argv[1]\n"
    "for f in sorted(os.listdir(d)):\n"
    "    if f.endswith('.safetensors'):\n"
    "        p = os.path.join(d, f)\n"
    "        fd = os.open(p, os.O_RDONLY)\n"
    "        os.posix_fadvise(fd, 0, os.fstat(fd).st_size, os.POSIX_FADV_DONTNEED)\n"
    "        os.close(fd)\n"
)


def _scheduler_fields(output: str) -> dict[str, str]:
    return dict(token.split("=", 1) for token in output.split() if "=" in token)


def overlap_room(profile: ModelProfile, site: SiteConfig) -> tuple[bool, str]:
    """Check node-wide cards and RAM, and every user's reserved-core ledger."""

    def query(args: list[str]) -> str:
        result = subprocess.run(
            args, capture_output=True, text=True, check=False, timeout=15
        )
        if result.returncode:
            raise ValueError(result.stderr.strip() or "scheduler query failed")
        return result.stdout

    try:
        node = _scheduler_fields(
            query(["scontrol", "show", "node", site.gpu_host, "-o"])
        )
        configured = dict(item.split("=", 1) for item in node["CfgTRES"].split(","))
        allocated = dict(
            item.split("=", 1) for item in node["AllocTRES"].split(",") if item
        )
        cards = int(configured["gres/gpu"]) - int(allocated.get("gres/gpu", "0"))
        memory = int(node["RealMemory"]) - int(node["AllocMem"])
        reservation = _scheduler_fields(
            query(["scontrol", "show", "reservation", site.reservation, "-o"])
        )
        cores = int(reservation["CoreCnt"])
        ledger = query(["squeue", "-h", "-w", site.gpu_host, "-o", "%i|%u|%T|%C|%v"])
        for row in ledger.splitlines():
            job_id, user, state, cpus, reserved = (
                part.strip() for part in row.split("|")
            )
            if not job_id or not user:
                raise ValueError("core ledger lacks job ownership")
            if reserved == site.reservation and state != "PENDING":
                cores -= int(cpus)
        requested = re.fullmatch(
            r"(\d+(?:\.\d+)?)([KMGT]?)", profile.slurm.memory.upper()
        )
        if requested is None or float(requested[1]) <= 0:
            raise ValueError("serve memory must be a positive bounded request")
        required_memory = (
            float(requested[1])
            * {"K": 1 / 1024, "": 1, "M": 1, "G": 1024, "T": 1024 * 1024}[requested[2]]
        )
        deficits = []
        if cards < profile.slurm.gpus:
            deficits.append(f"cards {cards} < {profile.slurm.gpus}")
        if cores < profile.slurm.cpus:
            deficits.append(f"cores {cores} < {profile.slurm.cpus}")
        if memory < required_memory:
            deficits.append(f"memory {memory} MiB < {required_memory:g} MiB")
        return not deficits, ", ".join(deficits) or "cards, cores and memory available"
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
        return False, f"cannot establish overlap room: {error}"


# A node in one of these states can accept a new allocation. DRAINING, DRAINED,
# DOWN, FAIL, MAINT and NOT_RESPONDING cannot, and neither can PLANNED: the
# backfill scheduler has already promised that node to a higher-priority job,
# so a new allocation there waits for that job rather than starting. COMPLETING
# stays: it is a cleanup state that returns to idle by itself, like an
# allocation about to start, whereas every excluded state here clears only on
# an operator's action or on another job finishing first.
_HOSTING_NODE_STATES = frozenset({"idle", "mixed", "allocated", "completing"})


def _scheduler_query(args: list[str]) -> str:
    """Run one scheduler query and return its stdout, or raise ``ValueError``."""
    result = subprocess.run(
        args, capture_output=True, text=True, check=False, timeout=15
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or f"{args[0]} query failed")
    return result.stdout


def _node_is_hostable(state: str) -> bool:
    """Whether a node in *state* can take a new allocation.

    ``sinfo`` reports a node as ``draining``, ``idle*`` or ``allocated``;
    ``scontrol`` reports ``State=DRAINING`` or ``IDLE+DRAIN``. A base state
    that can run work is not enough on its own: a node carrying a drain flag,
    or the ``*`` marker that means it is not responding, cannot start anything
    whatever its base state says.
    """
    raw = state.strip()
    if raw.endswith("*"):
        return False
    words = [re.sub(r"[^a-z]", "", part.lower()) for part in raw.split("+")]
    if any(word.startswith("drain") for word in words):
        return False
    return bool(words) and words[0] in _HOSTING_NODE_STATES


def partition_replacement_refusal(
    partition: str, *, query: Callable[[list[str]], str] = _scheduler_query
) -> str | None:
    """Refuse a replacement when no node of *partition* could start it.

    Cancelling a serve is only safe while its replacement has somewhere to run.
    A partition whose every node is drained, down or failing has nowhere, and on
    a single-node partition one drain is enough: the lane would sit with no
    engine until an administrator resumes the node, which for a standing service
    is worse than the restart not happening.

    Returns a message naming each unusable node and its scheduler reason, or
    ``None`` when at least one node could host the replacement. A partition
    whose state cannot be read is not treated as drained: an unreadable answer
    is not evidence of an unusable node, and refusing on it would block a
    restart when the scheduler is briefly unreachable.
    """
    try:
        listing = query(["sinfo", "-h", "-p", partition, "-N", "-o", "%N|%T|%E"])
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    nodes = [
        tuple(part.strip() for part in line.split("|", 2))
        for line in listing.splitlines()
        if line.strip()
    ]
    if not nodes:
        return None
    blocked: list[str] = []
    for node, state, reason in nodes:
        if _node_is_hostable(state):
            return None
        if reason.strip().lower() in {"", "(null)", "none"}:
            reason = ""
        blocked.append(f"{node} {state.strip()}" + (f" ({reason})" if reason else ""))
    return (
        f"partition {partition} has no node that could host a replacement: "
        + "; ".join(blocked)
    )


def slurm_log_path(output_name: str, *, ensure_directory: bool = False) -> Path:
    """Resolve stdout outside the submit directory and prepare it for submission."""
    directory = Path.home() / ".local" / "state" / "ambix" / "slurm-logs"
    if ensure_directory:
        directory.mkdir(parents=True, exist_ok=True)
    return directory / output_name


def _sbatch_headers(
    *,
    job_name: str,
    partition: str,
    account: str,
    reservation: str | None,
    gpus: int,
    cpus: int,
    memory: str,
    time_limit: str,
    output_name: str,
) -> list[str]:
    headers = [
        "#!/bin/bash",
        f"#SBATCH --job-name={job_name}",
        f"#SBATCH --partition={partition}",
    ]
    if reservation:
        headers.append(f"#SBATCH --reservation={reservation}")
    headers.append(f"#SBATCH --account={account}")
    if gpus > 0:
        headers.append(f"#SBATCH --gres=gpu:{gpus}")
    headers.extend(
        [
            f"#SBATCH --cpus-per-task={cpus}",
            f"#SBATCH --mem={memory}",
            f"#SBATCH --time={time_limit}",
            f"#SBATCH --output={slurm_log_path(output_name)}",
        ]
    )
    return headers


# Request paths hit on a fixed cadence by watchers, health checks and catalog
# polling. Suppressing their access lines keeps the engine's own batch and
# decode lines readable in a log that is otherwise 60% polling. Only these
# exact prefixes are excluded: /v1/messages and /v1/chat/completions carry no
# matching prefix and stay in the log.
_ACCESS_LOG_EXCLUDE_PREFIXES = ("/metrics", "/v1/models", "/health")


def _append_option(
    args: list[str],
    flag: str,
    value: str | int | float | Path | None,
) -> None:
    if value is None:
        return
    args.extend([flag, str(value)])


def _append_flag(args: list[str], flag: str, enabled: bool) -> None:
    if enabled:
        args.append(flag)


def _render_shell_command(args: list[str]) -> str:
    command = shlex.join(args)
    return command.replace(_MODEL_DIR_TOKEN, '"$MODEL_DIR"').replace(
        _PORT_TOKEN, '"$PORT"'
    )


def _build_sglang_args(profile: ModelProfile, site: SiteConfig) -> list[str]:
    """Build common SGLang launch_server arguments."""
    engine = profile.engine
    auto_pool = engine.auto_size_kv_pool and engine.max_total_tokens is None
    max_tokens = engine.max_total_tokens or profile.model.max_context
    if engine.container is not None:
        # Serve from the vendor image. The interpreter is the container's, not
        # the engine venv's, so none of the host venv/LD_LIBRARY_PATH plumbing
        # applies. --nv exposes the driver; the binds cover the weights on GPFS
        # and the job-scoped scratch that TMPDIR points at (apptainer mounts
        # $HOME itself, but neither of these).
        interpreter = [
            "apptainer",
            "exec",
            "--nv",
            "--bind",
            f"{site.base_dir}:{site.base_dir}",
            "--bind",
            "/scratch_local:/scratch_local",
            engine.container.sif_path,
            "python3",
        ]
        repo_root = Path(__file__).resolve().parents[2]
        for bind in engine.container.binds:
            source = repo_root / bind.source
            interpreter[3:3] = ["--bind", f"{source}:{bind.target}:ro"]
    else:
        interpreter = [str(site.python_path(profile.engine.type))]
    args = [
        *interpreter,
        "-m",
        "sglang.launch_server",
        "--model",
        _MODEL_DIR_TOKEN,
        "--served-model-name",
        profile.model.served_name,
        "--tensor-parallel-size",
        str(engine.tensor_parallel),
        "--mem-fraction-static",
        str(engine.mem_fraction_static),
        "--chunked-prefill-size",
        str(engine.chunked_prefill_size),
        "--attention-backend",
        engine.attention_backend,
        "--host",
        "0.0.0.0",
        "--port",
        _PORT_TOKEN,
    ]
    _append_option(args, "--max-running-requests", engine.max_running_requests)
    _append_option(args, "--schedule-policy", engine.schedule_policy)
    _append_option(args, "--max-queued-requests", engine.max_queued_requests)

    # Omitted entirely when the profile asks the engine to size the pool, so
    # SGLang computes it from the memory left after weights rather than from a
    # figure derived here.
    if not auto_pool:
        _append_option(args, "--max-total-tokens", max_tokens)

    _append_flag(
        args,
        "--enable-hierarchical-cache",
        engine.enable_hierarchical_cache,
    )
    _append_option(args, "--hicache-ratio", engine.hicache_ratio)
    _append_option(args, "--hicache-write-policy", engine.hicache_write_policy)
    _append_option(args, "--hicache-mem-layout", engine.hicache_mem_layout)
    _append_flag(args, "--trust-remote-code", engine.trust_remote_code)
    _append_flag(args, "--enable-mixed-chunk", engine.enable_mixed_chunk)
    _append_flag(args, "--enable-p2p-check", engine.enable_p2p_check)
    _append_flag(args, "--disable-cuda-graph", engine.disable_cuda_graph)
    _append_flag(
        args,
        "--disable-piecewise-cuda-graph",
        engine.disable_piecewise_cuda_graph,
    )
    _append_flag(
        args,
        "--disable-custom-all-reduce",
        engine.disable_custom_all_reduce,
    )
    # Note: --enable-auto-tool-choice is vLLM-only; SGLang enables
    # tool calls automatically when --tool-call-parser is set.
    _append_option(args, "--moe-runner-backend", engine.moe_runner_backend)
    _append_option(
        args,
        "--flashinfer-mxfp4-moe-precision",
        engine.flashinfer_mxfp4_moe_precision,
    )
    # SGLang's CLI uses --fp8-gemm-backend even though the internal
    # ServerArgs attribute is named fp8_gemm_runner_backend.
    _append_option(
        args,
        "--fp8-gemm-backend",
        engine.fp8_gemm_runner_backend,
    )
    _append_option(args, "--ep-size", engine.ep_size)
    _append_option(args, "--cuda-graph-max-bs", engine.cuda_graph_max_bs)
    _append_option(
        args,
        "--cuda-graph-max-bs-decode",
        engine.cuda_graph_max_bs_decode,
    )
    _append_flag(
        args,
        "--enable-decoder-swa-bounded-replay",
        engine.enable_decoder_swa_bounded_replay,
    )
    _append_flag(args, "--enable-metrics", engine.enable_metrics)
    # SGLang takes the prefixes as one option group (nargs="*"). The spelling
    # is the one the serving environment's `--help` prints.
    args.extend(
        ["--uvicorn-access-log-exclude-prefixes", *_ACCESS_LOG_EXCLUDE_PREFIXES]
    )
    _append_flag(
        args,
        "--weight-loader-disable-mmap",
        engine.weight_loader_disable_mmap,
    )
    _append_option(args, "--kv-cache-dtype", engine.kv_cache_dtype)
    _append_option(args, "--context-length", engine.context_length)
    _append_option(args, "--speculative-algorithm", engine.speculative_algorithm)
    _append_option(
        args,
        "--speculative-dspark-block-size",
        engine.speculative_dspark_block_size,
    )

    if engine.parsers.tool_call:
        _append_option(args, "--tool-call-parser", engine.parsers.tool_call)
    if engine.parsers.reasoning:
        _append_option(args, "--reasoning-parser", engine.parsers.reasoning)

    return args


def engine_environment_problems(
    profile: ModelProfile,
    site: SiteConfig,
) -> list[str]:
    """Return the reasons a serve for *profile* cannot start, or an empty list.

    Rendering a script does not need the environment to exist; submitting a job
    does. Every serve runs the registry publish/write steps against the engine
    venv's interpreter, so that interpreter is required even when the engine
    itself runs from a container, and a container serve additionally needs its
    image on disk because the GPU node has no egress to pull one.

    Checking here turns a missing environment into a refusal at submit naming
    the command that fixes it. Left unchecked it surfaces as a job that dies on
    the compute node after the allocation is granted -- burning a queue slot and
    reading as a serve fault rather than an unprovisioned environment.
    """
    problems: list[str] = []
    python = site.python_path(profile.engine.type)
    if not python.is_file():
        problems.append(
            f"Engine environment for {profile.engine.type!r} is not provisioned: "
            f"no interpreter at {python}.\n"
            f"  Provision it with: imas-ambix agent setup {profile.engine.type}"
        )
    else:
        from imas_ambix.agent.envs.record import environment_problems

        problems.extend(
            environment_problems(
                profile.engine.type,
                site.venv_path(profile.engine.type),
            )
        )
    container = profile.engine.container
    if container is not None and not Path(container.sif_path).is_file():
        problems.append(
            f"Container image for {profile.slug!r} is missing: "
            f"no file at {container.sif_path}.\n"
            f"  Build it on a network-enabled partition with: "
            f"apptainer pull {container.sif_path} docker://{container.image}"
        )
    return problems


def _build_serve_command(profile: ModelProfile, site: SiteConfig) -> str:
    engine = profile.engine

    if engine.type == "sglang":
        args = _build_sglang_args(profile, site)
        return _render_shell_command(args)

    if engine.type == "vllm":
        python = str(site.python_path(profile.engine.type))
        max_tokens = engine.max_total_tokens or profile.model.max_context
        args = [
            python,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            _MODEL_DIR_TOKEN,
            "--served-model-name",
            profile.model.served_name,
            "--tensor-parallel-size",
            str(engine.tensor_parallel),
            "--max-model-len",
            str(max_tokens),
            "--gpu-memory-utilization",
            str(engine.mem_fraction_static),
            "--host",
            "0.0.0.0",
            "--port",
            _PORT_TOKEN,
            "--middleware",
            _CATALOG_MIDDLEWARE,
            "--middleware",
            _THINK_MARKER_MIDDLEWARE,
        ]
        _append_flag(args, "--trust-remote-code", engine.trust_remote_code)
        # vLLM's equivalent takes the prefixes as one comma-separated value
        # rather than as separate arguments.
        args.extend(
            [
                "--disable-access-log-for-endpoints",
                ",".join(_ACCESS_LOG_EXCLUDE_PREFIXES),
            ]
        )
        _append_option(args, "--tokenizer", site.tokenizer_dir(profile))
        _append_flag(
            args,
            "--enable-auto-tool-choice",
            engine.enable_auto_tool_choice,
        )
        if engine.parsers.tool_call:
            _append_option(args, "--tool-call-parser", engine.parsers.tool_call)
        if engine.parsers.reasoning:
            _append_option(args, "--reasoning-parser", engine.parsers.reasoning)
        _append_option(args, "--max-num-seqs", engine.max_num_seqs)
        _append_option(args, "--max-num-batched-tokens", engine.max_num_batched_tokens)
        # Only emitted above one: a profile that wants a single engine must
        # produce the command it produced before this option existed, so an
        # unrelated change cannot be attributed to it.
        if engine.data_parallel > 1:
            _append_option(args, "--data-parallel-size", engine.data_parallel)
        _append_option(args, "--kv-offloading-size", engine.kv_offloading_size)
        if engine.kv_cache_dtype:
            _append_option(args, "--kv-cache-dtype", engine.kv_cache_dtype)
        # KV block size (MiniMax M3 MSA requires --block-size 128).
        _append_option(args, "--block-size", engine.block_size)
        _append_option(args, "--tokenizer-mode", engine.tokenizer_mode)
        _append_option(args, "--moe-backend", engine.moe_backend)
        _append_flag(args, "--enable-expert-parallel", engine.enable_expert_parallel)
        # MTP speculative decoding (GLM-5.2): draft several tokens per step.
        if engine.speculative_method and (
            engine.speculative_model or engine.speculative_draft_sample_method
        ):
            # A separate draft-model checkpoint, or a draft-sampling strategy
            # (DSpark's module is fused into the checkpoint rather than a
            # distinct draft-model path), forces the compact-JSON form.
            import json as _json

            spec = {}
            if engine.speculative_model:
                spec["model"] = engine.speculative_model
            spec["method"] = engine.speculative_method
            spec["num_speculative_tokens"] = engine.speculative_num_tokens or 3
            if engine.speculative_draft_sample_method:
                spec["draft_sample_method"] = engine.speculative_draft_sample_method
            args.extend(["--speculative-config", _json.dumps(spec)])
        else:
            _append_option(
                args, "--speculative-config.method", engine.speculative_method
            )
            _append_option(
                args,
                "--speculative-config.num_speculative_tokens",
                engine.speculative_num_tokens,
            )
        return _render_shell_command(args)

    if engine.type != "ktransformers":
        msg = f"Unsupported engine type: {engine.type}"
        raise ValueError(msg)

    # KTransformers: SGLang + KT flags
    args = _build_sglang_args(profile, site)

    kt = engine.ktransformers
    if kt is None:
        msg = "KTransformers engine requires engine.ktransformers settings"
        raise ValueError(msg)

    args.extend(
        [
            "--kt-weight-path",
            _MODEL_DIR_TOKEN,
            "--kt-method",
            kt.method,
            "--kt-cpuinfer",
            str(kt.cpuinfer),
            "--kt-threadpool-count",
            str(kt.threadpool_count),
            "--kt-num-gpu-experts",
            str(kt.gpu_experts),
        ]
    )
    _append_flag(
        args,
        "--disable-shared-experts-fusion",
        kt.disable_shared_experts_fusion,
    )
    _append_option(
        args,
        "--kt-gpu-prefill-token-threshold",
        kt.gpu_prefill_token_threshold,
    )
    _append_flag(
        args,
        "--kt-enable-dynamic-expert-update",
        kt.enable_dynamic_expert_update,
    )
    _append_option(args, "--kt-expert-placement-strategy", kt.expert_placement_strategy)
    return _render_shell_command(args)


def generate_serve_script(
    profile: ModelProfile,
    site: SiteConfig,
    port: int = 18800,
    api_key: str | None = None,
    *,
    server: SiteServerConfig | None = None,
    receipts_enabled: bool = True,
    held: bool = False,
) -> str:
    """Generate a SLURM batch script for serving a model profile.

    Parameters
    ----------
    api_key : str | None
        When set, the server requires ``Authorization: Bearer <key>``
        on ``/v1/*`` endpoints.  Injected via ``VLLM_API_KEY`` env var
        (vLLM) or ``--api-key`` flag (SGLang) to avoid leaking in
        ``ps aux`` output.
    server : SiteServerConfig | None
        The declared server this serve is placed on. ``None`` resolves the
        site's sole default server, whose partition, account and reservation are
        the flat site fields. The family the serve records is the placement's
        when it declares one, and the site's engine-side family otherwise,
        because the flat fields declare no cards.
    receipts_enabled : bool
        When true (the default), the generated script starts a background
        receipts recorder against its own engine for the whole life of the
        job, so throughput and speculative-decode receipts accumulate
        without an operator starting one by hand.
    held : bool
        Keep the registration out of routing until restart validates and releases it.
    """
    model_dir = site.model_dir(profile)
    placement = server if server is not None else site.declared_servers[0]
    # A serve records the cards it runs on with the family its placement
    # declares. Where the site declares none -- which is what the flat fields do
    # -- the family is not a declaration at all, so the launch's own statement
    # about this site's hardware stands in rather than a falsified one. Every
    # engine must carry a family because routing reads topology from the
    # registration.
    engine_family = placement.accelerator_family or _SITE_ENGINE_ACCELERATOR_FAMILY
    catalog_env_block = ""
    if profile.engine.type == "vllm":
        precision = profile.model.checkpoint_precision
        if precision is None or not precision.strip():
            raise ValueError("vLLM catalog serving requires model.checkpoint_precision")
        metadata = {
            profile.model.served_name: {
                "accelerator_family": engine_family,
                "accelerator_count": profile.slurm.gpus,
                "checkpoint_precision": precision,
            }
        }
        validate_catalog_metadata(metadata)
        repo_root = Path(__file__).resolve().parents[2]
        catalog_env_block = "\n".join(
            [
                "export AMBIX_VLLM_CATALOG_METADATA="
                + shlex.quote(json.dumps(metadata, separators=(",", ":"))),
                f"export PYTHONPATH={shlex.quote(str(repo_root))}:${{PYTHONPATH:-}}",
            ]
        )
    headers = _sbatch_headers(
        job_name=profile.slug,
        partition=placement.partition,
        account=placement.account,
        reservation=placement.reservation,
        gpus=profile.slurm.gpus,
        cpus=profile.slurm.cpus,
        memory=profile.slurm.memory,
        time_limit=profile.slurm.time_serve,
        output_name=f"{profile.slug}-%j.log",
    )
    headers.append(f"#SBATCH --comment=ambix-serve;port={port}")
    launch_command = _build_serve_command(profile, site)
    venv_bin = str(site.python_path(profile.engine.type).parent)
    is_kt = profile.engine.type == "ktransformers"
    repo_root = Path(__file__).resolve().parents[2]
    held_option = " --held" if held else ""
    # The server a serve is placed on is recorded so the endpoint document can
    # group its engines by it. A site that declares no servers writes none: its
    # single implicit server is the host the flat fields already name, and
    # recording it would change a script for a configuration that has not.
    server_option = (
        f" \\\n        --server {shlex.quote(placement.name)}" if site.servers else ""
    )
    registry_write = (
        f"-m imas_ambix.agent.registry write{held_option}{server_option}"
    )
    registry_dir = site.serve_registry_dir
    registry_python = site.python_path(profile.engine.type)
    checkpoint_precision = profile.model.checkpoint_precision or "unknown"
    # The checkpoint this serve loads, as ``<hf_repo>@<revision>``. The served
    # name is deliberately held stable across a rotation, so the registration
    # and the published endpoint carry this instead: the name says which release
    # is answered under, not which weights are loaded. An unpinned profile names
    # its repository with ``unpinned`` in place of the commit, so the absence of
    # a pin is visible rather than silently reading as an identity.
    checkpoint_id = f"{profile.model.hf_repo}@{profile.model.revision or 'unpinned'}"
    # A pinned profile carries the commit its weights were fetched at into the
    # serve's own log. The weights directory alone does not identify the
    # checkpoint a run loaded: one repository can publish more than one release,
    # and a default branch moves after a download, so a directory name is not a
    # record of what was fetched into it.
    revision_assignment = ""
    revision_banner = ""
    if profile.model.revision is not None:
        revision_assignment = (
            f"\n        REVISION={shlex.quote(profile.model.revision)}"
        )
        revision_banner = '\n        echo "  revision: $REVISION"'

    # Launch the drain-forensics sidecar first thing, so it samples the whole
    # job life including the teardown/kill window. The serving job is the
    # longest-lived job on the node and the most teardown-prone (it holds the
    # GPUs for days), so it is precisely the job that must be instrumented.
    # Guarded so a missing script (e.g. a wheel install without scripts/) is a
    # no-op rather than a serve failure under `set -e`.
    sidecar_block = dedent(
        f"""
        # Drain forensics: per-second cgroup PID state + wchan, nvidia-smi, and
        # node State/Reason → /work/projects/imas_gpu/logs/drain-sidecar-$SLURM_JOB_ID.*
        # SIGTERM-immune, so it samples through the kill window where an
        # unkillable (D-state) process shows itself; SIGKILL reaps it at the end.
        _AMBIX_SIDECAR={shlex.quote(str(_DRAIN_SIDECAR))}
        if [[ -f "$_AMBIX_SIDECAR" ]]; then
            bash "$_AMBIX_SIDECAR" &
        else
            echo "[$(date)] WARNING: drain sidecar not found at $_AMBIX_SIDECAR" >&2
        fi
        """
    ).strip()

    # Serving receipts: a background sampler that scrapes this job's own
    # /metrics on an interval and appends one row per sample to a durable,
    # per-job file under the shared agents directory, so the job's whole
    # throughput life is a readable record without an operator starting a
    # recorder by hand (see imas_ambix/agent/serving_receipts.py). Started
    # only when *receipts_enabled*, right after the engine process itself is
    # launched so the very first samples (including the startup window) are
    # captured; a failed scrape is skipped by the recorder rather than
    # raised, so it tolerates the engine not answering /metrics yet.
    receipts_dir = site.receipts_dir
    receipts_launch = ""
    if receipts_enabled:
        receipts_launch = "\n".join(
            [
                f'_RECEIPTS_PATH="$_RECEIPTS_DIR/{profile.slug}-$SLURM_JOB_ID.jsonl"',
                f"PYTHONPATH={shlex.quote(str(repo_root))}:${{PYTHONPATH:-}} \\",
                '    "$_REGISTRY_PYTHON" -m imas_ambix.agent.serving_receipts \\',
                '    --base-url "http://$(hostname):$PORT" \\',
                '    --receipts-path "$_RECEIPTS_PATH" \\',
                "    --interval 5 \\",
                '    --job-id "$SLURM_JOB_ID" \\',
                f"    --profile-slug {shlex.quote(profile.slug)} \\",
                f"    --served-name {shlex.quote(profile.model.served_name)} \\",
                f'    --gpus "${{SLURM_GPUS_ON_NODE:-{profile.slurm.gpus}}}" &',
                "_RECEIPTS_PID=$!",
            ]
        )

    # KTransformers needs extra env vars and fadvise evictor
    kt_env_block = ""
    if is_kt:
        evictor_python = shlex.quote(str(site.python_path(profile.engine.type)))
        engine_venv = site.venv_path(profile.engine.type)
        # Glob the interpreter directory rather than naming a version: the
        # engine environment's Python follows its own requires-python, and a
        # literal here silently pointed at a path that no longer existed after
        # a version bump.
        cu13_lib = (
            f"$(echo {shlex.quote(str(engine_venv))}"
            "/lib/python3.*/site-packages/nvidia/cu13/lib)"
        )
        fadvise_cmd = (
            f'{evictor_python} -c {shlex.quote(_FADVISE_DROP_CODE)} "$MODEL_DIR"'
        )
        kt_env_block = dedent(
            f"""
            # Force glibc to return freed memory to the OS immediately,
            # reducing heap fragmentation under the tight cgroup limit.
            export MALLOC_TRIM_THRESHOLD_=0
            # Force large allocations (>32KB) through mmap instead of heap;
            # mmap pages are returned to the OS on free, avoiding fragmentation.
            export MALLOC_MMAP_THRESHOLD_=32768
            # PyTorch allocator: expandable_segments avoids fragmentation by
            # growing segments on demand rather than pre-allocating the full pool.
            # Required for FP8 KT models (GLM-5.1, MiMo-V2.5-Pro) under
            # the 650 GB CPU cgroup limit.
            export PYTORCH_ALLOC_CONF=expandable_segments:True

            # sglang-kernel ships pre-compiled CUDA 13 binaries; expose the
            # nvidia-cu13 runtime libs so they can be loaded alongside the
            # CUDA 12.6 PyTorch stack (the driver supports both).
            _CU13_LIB={cu13_lib}
            if [[ -d "$_CU13_LIB" ]]; then
                export LD_LIBRARY_PATH="${{_CU13_LIB}}:${{LD_LIBRARY_PATH:-}}"
            fi
            """
        ).strip()
    else:
        fadvise_cmd = None

    evictor_block = ""
    if is_kt and fadvise_cmd:
        evictor_block = dedent(
            f"""
            # Event-driven page cache cleanup — wait for the server to finish
            # ALL loading phases (shard loading + KT expert loading + warmup),
            # then drop mmap'd safetensor pages from the page cache.
            (
                LOG_FILE="ambix-serve-$SLURM_JOB_ID.log"
                for _i in $(seq 1 300); do
                    if grep -q "fired up" "$LOG_FILE" 2>/dev/null; then
                        sleep 5
                        if {fadvise_cmd} 2>/dev/null; then
                            echo "[$(date)] Post-startup: dropped safetensor page cache"
                        fi
                        echo "[$(date)] === Memory diagnostics ==="
                        CGROUP_ROOT="/sys/fs/cgroup/system.slice/slurmstepd.scope"
                        CGROUP_PATH="$CGROUP_ROOT/job_${{SLURM_JOB_ID}}"
                        CURRENT=$(cat "${{CGROUP_PATH}}/memory.current" \
                            2>/dev/null || echo N/A)
                        MAX=$(cat "${{CGROUP_PATH}}/memory.max" 2>/dev/null || echo N/A)
                        echo "cgroup memory.current: $CURRENT"
                        echo "cgroup memory.max: $MAX"
                        for pid in $(pgrep -P $SERVER_PID 2>/dev/null | head -8); do
                            if [[ -f /proc/$pid/smaps_rollup ]]; then
                                echo "--- PID $pid ---"
                                grep -E "Rss:|Anonymous:|Shared|Private" \
                                    /proc/$pid/smaps_rollup 2>/dev/null | head -10
                            fi
                        done
                        echo "[$(date)] === End diagnostics ==="
                        break
                    fi
                    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
                        break
                    fi
                    sleep 10
                done
            ) &
            _EVICTOR_PID=$!
            """
        ).strip()

    # API key injection — keep the key out of /proc/<pid>/cmdline and
    # out of any kernel-recorded "Killed ... <argv>" trace that SLURM
    # prints when a worker dies.  We write the key to a mode-0600 file
    # under $TMPDIR (via a heredoc; bash never substitutes it onto a
    # command line), then:
    #   vLLM   — export VLLM_API_KEY (engine reads it natively).
    #   SGLang — exec via a tiny launcher.py that appends --api-key
    #            to sys.argv after exec, so the kernel cmdline only
    #            shows `python launcher.py ...`.
    api_key_block = ""
    if api_key:
        key_lines = [
            "# Write API key to a mode-600 file in TMPDIR — the key is",
            "# delivered via heredoc (not on a command line) so it never",
            "# appears in /proc/<pid>/cmdline or bash error traces.",
            "umask 077",
            "cat > \"$TMPDIR/.api-key\" << 'AMBIX_KEY_EOF'",
            api_key,
            "AMBIX_KEY_EOF",
            'chmod 600 "$TMPDIR/.api-key"',
        ]
        if profile.engine.type == "vllm":
            key_lines.append('export VLLM_API_KEY="$(cat "$TMPDIR/.api-key")"')
        else:
            # sglang.launch_server is a script-style module — its
            # server start-up runs in its `if __name__ == '__main__':`
            # block.  Replicate that here, gated by the same guard so
            # SGLang's multiprocessing-spawn children don't recurse
            # back through our launcher.
            launcher_py = (
                "import os, sys\n"
                "if __name__ == '__main__':\n"
                "    key = os.environ.pop('_AMBIX_API_KEY', '')\n"
                "    if key:\n"
                "        sys.argv.extend(['--api-key', key])\n"
                "    from sglang.srt.plugins import load_plugins\n"
                "    from sglang.launch_server import (\n"
                "        prepare_server_args, run_server, kill_process_tree,\n"
                "    )\n"
                "    load_plugins()\n"
                "    server_args = prepare_server_args(sys.argv[1:])\n"
                "    try:\n"
                "        run_server(server_args)\n"
                "    finally:\n"
                "        kill_process_tree(os.getpid(), include_parent=False)\n"
            )
            key_lines.extend(
                [
                    "cat > \"$TMPDIR/launcher.py\" << 'AMBIX_LAUNCHER_EOF'",
                    launcher_py.rstrip(),
                    "AMBIX_LAUNCHER_EOF",
                    'chmod 600 "$TMPDIR/launcher.py"',
                    'export _AMBIX_API_KEY="$(cat "$TMPDIR/.api-key")"',
                ]
            )
            launch_command = launch_command.replace(
                "-m sglang.launch_server", '"$TMPDIR/launcher.py"', 1
            )
        api_key_block = "\n".join(key_lines)

    # Profile-declared extra env (kernel/backend quirks set via env, not flags).
    env_block = "\n".join(
        f"export {k}={shlex.quote(str(v))}" for k, v in profile.engine.env.items()
    )
    # Resolved by the shell at run time, for the same reason as cu13_lib above.
    site_packages = (
        f"$(echo {shlex.quote(str(site.venv_path(profile.engine.type)))}"
        "/lib/python3.*/site-packages)"
    )

    # The engine venv's vendored CUDA and torch libraries belong on
    # LD_LIBRARY_PATH only when the engine runs against that venv. Apptainer
    # passes the host environment into the container, so exporting them for a
    # container serve puts host torch and CUDA libraries ahead of the image's
    # own on the loader path, where they are the wrong build for it. The
    # registry steps still run outside the container against the host
    # interpreter, so that path is resolved separately and stays.
    host_engine_lib_block = ""
    if profile.engine.container is None:
        host_engine_lib_block = dedent(
            f"""
            # Expose vendored nvidia libs (cuDNN, cuSPARSELt, NCCL, etc.)
            # installed by pip/uv into per-package subdirs under nvidia/.
            _SITE={site_packages}
            for _nv_lib in "$_SITE"/nvidia/*/lib; do
                if [[ -d "$_nv_lib" ]]; then
                    export LD_LIBRARY_PATH="${{_nv_lib}}:${{LD_LIBRARY_PATH:-}}"
                fi
            done
            # PyTorch shared libs (libtorch.so, libc10.so, etc.) for engine
            # C extensions
            export LD_LIBRARY_PATH="${{_SITE}}/torch/lib:${{LD_LIBRARY_PATH:-}}"
            """
        ).strip()

    script_body = dedent(
        f"""
        set -euo pipefail

        export TMPDIR=/scratch_local/$SLURM_JOB_ID
        mkdir -p "$TMPDIR"

        # Reclaim KV-offload buffers orphaned by an earlier serve.
        #
        # The offload store is a file in /dev/shm, not ordinary heap, so it is
        # bounded by that tmpfs (756 GiB here, half of RAM) rather than by the
        # job's --mem, and a cancelled serve leaves its buffer behind: measured
        # 2026-09-15, a 128 GiB file survived the scancel with no process
        # holding it. Nothing else reclaims these -- the node is not rebooted
        # between serves -- so without this sweep each restart permanently
        # consumes its own buffer's worth of shared memory and the NEXT restart
        # fails at KV-connector init with "Insufficient space in /dev/shm".
        # The failure is far from its cause: the buffer that fills the tmpfs
        # belongs to a job that ended, and the job that dies is innocent.
        #
        # Scoped by ownership and by whether anything still maps the file, so a
        # concurrently serving profile's buffer is left alone. A file we do not
        # own is skipped before the holder test rather than relying on rm to
        # fail, and an unreadable /proc entry (another user's process) cannot
        # make a held file look free, because that file failed the -O test.
        for _buf in /dev/shm/vllm_offload_*.mmap; do
            [ -e "$_buf" ] || continue
            [ -O "$_buf" ] || continue
            if grep -qF "$(basename "$_buf")" /proc/*/maps 2>/dev/null; then
                echo "offload buffer in use, leaving: $_buf"
            else
                echo "reclaiming orphaned offload buffer: $_buf"
                rm -f "$_buf"
            fi
        done
        df -h /dev/shm

        {sidecar_block}

        {api_key_block}

        {env_block}

        {catalog_env_block}

        {host_engine_lib_block}

        # TensorRT-LLM DeepGEMM kernel cache: use scratch-local to avoid GPFS
        # rename races when multiple TP workers compile cubins concurrently.
        export TRTLLM_DG_CACHE_DIR=$TMPDIR/.tensorrt_llm
        mkdir -p "$TRTLLM_DG_CACHE_DIR"

        # Torch inductor cache — same GPFS race avoidance
        export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/.torch_inductor
        mkdir -p "$TORCHINDUCTOR_CACHE_DIR"

        {kt_env_block}

        # CUDA toolkit for JIT kernel compilation (DeepGEMM, FlashInfer)
        if [[ -d /usr/local/cuda/bin ]]; then
            export PATH=/usr/local/cuda/bin:$PATH
            export CUDA_HOME=/usr/local/cuda
        fi

        # Ensure venv tools (ninja, etc.) are on PATH for JIT compilation
        export PATH={shlex.quote(venv_bin)}:$PATH

        MODEL_DIR={shlex.quote(str(model_dir))}{revision_assignment}
        PORT=${{AMBIX_PORT:-{port}}}
        _REGISTRY_DIR={shlex.quote(str(registry_dir))}
        _REGISTRY_PYTHON={shlex.quote(str(registry_python))}
        _REGISTRATION_ACTIVE=0
        _EVICTOR_PID=""
        _RECEIPTS_DIR={shlex.quote(str(receipts_dir))}
        mkdir -p "$_RECEIPTS_DIR"
        _RECEIPTS_PID=""

        cleanup_serve() {{
            if [[ -n "$_EVICTOR_PID" ]]; then
                kill "$_EVICTOR_PID" 2>/dev/null || true
            fi
            if [[ -n "$_RECEIPTS_PID" ]]; then
                kill "$_RECEIPTS_PID" 2>/dev/null || true
            fi
            if [[ "$_REGISTRATION_ACTIVE" == 1 ]]; then
                PYTHONPATH={shlex.quote(str(repo_root))}:${{PYTHONPATH:-}} \
                    "$_REGISTRY_PYTHON" -m imas_ambix.agent.registry remove \
                    --directory "$_REGISTRY_DIR" \
                    --job-id "$SLURM_JOB_ID" || true
                # Republish so the endpoint document stops advertising a
                # release whose origin is exiting.
                PYTHONPATH={shlex.quote(str(repo_root))}:${{PYTHONPATH:-}} \
                    "$_REGISTRY_PYTHON" -m imas_ambix.agent.registry publish \
                    --directory "$_REGISTRY_DIR" \
                    --released-job-id "$SLURM_JOB_ID" || true
            fi
        }}

        terminate_serve() {{
            if [[ -n "${{SERVER_PID:-}}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
                kill -TERM "$SERVER_PID" 2>/dev/null || true
            fi
        }}

        trap cleanup_serve EXIT
        trap terminate_serve TERM INT

        if [[ ! -f "$MODEL_DIR/config.json" ]]; then
            echo "Error: missing model config at $MODEL_DIR/config.json" >&2
            exit 1
        fi

        echo "[$(date)] Job details"
        echo "  profile: {profile.slug}"
        echo "  engine: {profile.engine.type}"
        echo "  job id: ${{SLURM_JOB_ID:-unknown}}"
        echo "  node: $(hostname)"
        echo "  allocated GPUs:"
        echo "    count=${{SLURM_GPUS_ON_NODE:-unknown}}"
        echo "    visible=${{CUDA_VISIBLE_DEVICES:-unknown}}"
        echo "  model dir: $MODEL_DIR"{revision_banner}
        echo "  port: $PORT"
        echo "  api_key: {("enabled" if api_key else "disabled")}"

        echo "[$(date)] GPU inventory"
        nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

        echo "[$(date)] Host memory"
        free -h

        _REGISTRATION_ACTIVE=1
        PYTHONPATH={shlex.quote(str(repo_root))}:${{PYTHONPATH:-}} \
            "$_REGISTRY_PYTHON" {registry_write} \
            --directory "$_REGISTRY_DIR" \
            --model-id {shlex.quote(profile.model.served_name)} \
            --host "$(hostname)" \
            --port "$PORT" \
            --job-id "$SLURM_JOB_ID" \
            --accelerator-count "${{SLURM_GPUS_ON_NODE:-{profile.slurm.gpus}}}" \
            --checkpoint-precision {shlex.quote(checkpoint_precision)} \
            --checkpoint {shlex.quote(checkpoint_id)} \
            --accelerator-family {shlex.quote(engine_family)}

        echo "[$(date)] Starting {profile.model.name} server"
        {launch_command} &
        SERVER_PID=$!

        {receipts_launch}


        {evictor_block}

        # Wait until the engine answers anonymously, then republish the
        # endpoint document so this serve (and every other live serve) is
        # discoverable by the launcher without an operator republish.
        READINESS_URL="http://$(hostname):$PORT/v1/models"
        _READY=0
        for _attempt in $(seq 1 300); do
            if ! kill -0 "$SERVER_PID" 2>/dev/null; then
                echo "[$(date)] server process exited during startup" >&2
                break
            fi
            if curl -fsS -m 5 "$READINESS_URL" >/dev/null 2>&1; then
                _READY=1
                break
            fi
            sleep 10
        done
        if [[ "$_READY" == 1 ]]; then
            echo "============================================="
            echo "{profile.model.name} is ready at http://$(hostname):$PORT"
            echo ""
            echo "Connect directly from a login or standard compute node:"
            echo "  http://$(hostname):$PORT"
            echo ""
            echo "Then verify with:"
            echo "  curl http://$(hostname):$PORT/v1/models"
            echo "============================================="
            PYTHONPATH={shlex.quote(str(repo_root))}:${{PYTHONPATH:-}} \
                "$_REGISTRY_PYTHON" -m imas_ambix.agent.registry publish \
                --directory "$_REGISTRY_DIR" || true
        else
            echo "============================================="
            echo "{profile.model.name} is still starting on $(hostname):$PORT"
            echo "(readiness poll expired; endpoint document not republished)"
            echo "============================================="
        fi

        wait "$SERVER_PID"
        """
    ).strip()
    return "\n".join([*headers, "", script_body, ""])


def router_address_gap(site: SiteConfig, port: int) -> str | None:
    """Why a router placed by the site's entry would not answer where consumers dial.

    A consumer either reads the router's address from the endpoint document,
    which the router's job republishes, or holds ``site.global_origin``, a
    fixed host and port. For the second kind a router submitted on another
    port, or to a partition without that host pinned, starts cleanly and
    serves nobody. None when the placement and the fixed address agree.
    """
    from urllib.parse import urlsplit

    from imas_ambix.agent.registry import host_name

    origin = urlsplit(site.global_origin)
    if not origin.hostname:
        return None
    if origin.port is not None and origin.port != port:
        return (
            f"consumers dial {site.global_origin}, and this router would "
            f"listen on port {port}"
        )
    node = site.router.node.strip()
    if node and host_name(node) == host_name(origin.hostname):
        return None
    where = (
        f"node {node}"
        if node
        else f"whichever {site.router.partition} node is free"
    )
    return (
        f"consumers holding the fixed address dial {site.global_origin}, and "
        f"this router would start on {where}. Once every consumer reads "
        f"routing_origins from {site.endpoint_document}, submit it there; "
        f"until then pin it with AMBIX_AGENT_ROUTER, for example "
        f'\'{{"partition": "{site.partition}", "reservation": '
        f'"{site.reservation}", "node": "{origin.hostname}"}}\''
    )


def generate_router_script(
    site: SiteConfig,
    *,
    port: int,
    cpus: int | None = None,
    memory: str | None = None,
    prefix_probe: bool = False,
    gate_file: Path | None = None,
) -> str:
    """Generate a CPU-only SLURM script for the standing router endpoint.

    The placement comes from the site's ``router`` entry, never from a GPU
    server's: the router is a CPU-only pass-through that both serving hosts are
    reached over the cluster network from, so a drain or a failure of either
    host must not end the routing. *cpus* and *memory* override the entry for a
    single submission; both fall back to it when unnamed.

    ``prefix_probe`` is written into the script rather than inherited from the
    submitting shell, so the running job carries a visible record of whether the
    diagnostic is on. A value that lives only in an invocation is a value nobody
    can audit afterwards, which is how this router once ran at a quarter of its
    configured admission ceiling without anyone being able to tell.

    ``gate_file`` is embedded the same way: when named, the script exports
    ``AMBIX_ROUTER_GATE_PATH`` so the submitted router reads the control file the
    submitter chose. A submitted job inherits the submitting shell's environment
    (no ``--export`` restriction is set in the header), but an exported variable
    is a value the running job carries and a reader can audit, whereas a value
    that lives only in the submitting invocation is one the job can silently be
    launched without. With no ``gate_file`` the script unsets
    ``AMBIX_ROUTER_GATE_PATH``, so the job resolves through the sources that
    remain, in order: the site control path (``SiteConfig.gate_control_path``,
    default ``<base_dir>/agents/control/router-gate.json``), then
    the lane document's sibling -- whatever the submitting shell happened to
    export. A no-option submission depends only on the generated script, never
    on the environment it was submitted from.
    """
    from imas_ambix.agent.profile import require_known_partition

    placement = site.router
    require_known_partition(placement.partition)
    resolved_cpus = placement.cpus if cpus is None else cpus
    resolved_memory = placement.memory if memory is None else memory
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if resolved_cpus < 1:
        raise ValueError("cpus must be positive")
    if not resolved_memory.strip():
        raise ValueError("memory must not be empty")

    headers = _sbatch_headers(
        job_name="ambix-router",
        partition=placement.partition,
        account=placement.account,
        reservation=placement.reservation.strip() or None,
        gpus=0,
        cpus=resolved_cpus,
        memory=resolved_memory,
        time_limit=_SUPPORTING_SERVICE_TIME_LIMIT,
        output_name="ambix-router-%j.log",
    )
    if placement.node.strip():
        headers.append(f"#SBATCH --nodelist={placement.node.strip()}")
    headers.append(f"#SBATCH --comment=ambix-router;port={port}")
    repo_root = Path(__file__).resolve().parents[2]
    command = shlex.join(
        [
            str(site.python_path("vllm")),
            "-c",
            "from imas_ambix.cli import main; main()",
            "agent",
            "router",
            "--host",
            "0.0.0.0",
            "--port",
            str(port),
        ]
    )
    probe_export = (
        "export AMBIX_ROUTER_PREFIX_PROBE=1   # prompt-prefix divergence probe"
        if prefix_probe
        else "# prefix probe off"
    )
    body_lines = [
        "set -euo pipefail",
        "",
        # ``/scratch_local`` is the GPU node's ephemeral NVMe and exists on no
        # CPU node, so the router's scratch has to fall back to ``/tmp``.
        "export TMPDIR=/scratch_local/$SLURM_JOB_ID",
        "[[ -d /scratch_local ]] || export TMPDIR=/tmp/ambix-router-$SLURM_JOB_ID",
        'mkdir -p "$TMPDIR"',
        f"export PYTHONPATH={shlex.quote(str(repo_root))}:${{PYTHONPATH:-}}",
        probe_export,
    ]
    from imas_ambix.agent.router import GATE_PATH_ENV

    if gate_file is not None:
        body_lines.append(
            f"export {GATE_PATH_ENV}={shlex.quote(str(gate_file))}"
            "   # gate control file in force"
        )
    else:
        body_lines.append(
            f"unset {GATE_PATH_ENV}"
            "   # unset, so resolution falls to the site control path, then the"
            " lane document's sibling"
        )
    body_lines.append(
        f'echo "[$(date)] Starting keyless Ambix router on $(hostname):{port}"'
    )
    registry_python = shlex.quote(str(site.python_path("vllm")))
    registry_dir = site.serve_registry_dir
    body_lines += [
        "",
        "# The router's address is published, not fixed: consumers read it from",
        "# the endpoint document, so it is republished when this router answers",
        "# and again when it exits, wherever the scheduler placed the job.",
        "# The registry directory is named rather than defaulted so the publish",
        "# reads the same directory the serve scripts wrote, whatever state",
        "# directory the job's own environment resolves.",
        "publish_address() {",
        f"    {registry_python} -m imas_ambix.agent.registry publish"
        f" --directory {shlex.quote(str(registry_dir))} || true",
        "}",
        "",
        f"{command} &",
        "ROUTER_PID=$!",
        """trap 'kill -TERM "$ROUTER_PID" 2>/dev/null || true' TERM INT""",
        "for _attempt in $(seq 1 60); do",
        '    kill -0 "$ROUTER_PID" 2>/dev/null || break',
        f'    if curl -fsS -m 5 "http://$(hostname):{port}/v1/models"'
        " >/dev/null 2>&1; then",
        "        publish_address",
        "        break",
        "    fi",
        "    sleep 5",
        "done",
        "_STATUS=0",
        'wait "$ROUTER_PID" || _STATUS=$?',
        "# A trapped signal ends the wait early; wait again for the router itself.",
        'if kill -0 "$ROUTER_PID" 2>/dev/null; then',
        "    _STATUS=0",
        '    wait "$ROUTER_PID" || _STATUS=$?',
        "fi",
        "publish_address",
        'exit "$_STATUS"',
    ]
    script_body = "\n".join(body_lines)
    return "\n".join([*headers, "", script_body, ""])


def generate_download_script(
    profile: ModelProfile,
    site: SiteConfig,
    *,
    cpus: int = 4,
    time_limit: str | None = None,
) -> str:
    """Generate a SLURM batch script for downloading model weights.

    Downloads run on a standard compute partition (not the GPU partition)
    because GPU nodes may lack outbound network access.

    *cpus* sizes both the allocation and the number of concurrent shard
    transfers, which are the same quantity: each worker is one connection being
    driven by one core. *time_limit* overrides the profile's own
    ``time_download`` -- a debug partition caps wall clock at an hour, and a
    request above a partition's limit pends forever rather than being trimmed
    to fit. A transfer cut short by either is resumable, because the
    already-fetched shards are complete files in the target directory.
    """
    model_dir = site.model_dir(profile)
    cache_dir = site.cache_dir(profile)
    hf_bin = str(site.hf_path(profile.engine.type))
    headers = _sbatch_headers(
        job_name=f"download-{profile.slug}",
        partition=site.download_partition,
        account=site.account,
        reservation=None,
        gpus=0,
        cpus=cpus,
        memory="16G",
        time_limit=time_limit or profile.slurm.time_download,
        output_name=f"download-{profile.slug}-%j.log",
    )
    download_argv = [
        hf_bin,
        "download",
        profile.model.hf_repo,
        "--local-dir",
        _MODEL_DIR_TOKEN,
        "--max-workers",
        str(cpus),
    ]
    if profile.model.revision is not None:
        download_argv += ["--revision", _REVISION_TOKEN]
    download_command = (
        shlex.join(download_argv)
        .replace(_MODEL_DIR_TOKEN, '"$MODEL_DIR"')
        .replace(_REVISION_TOKEN, '"$REVISION"')
    )
    lines = [
        "set -euo pipefail",
        "",
        "export TMPDIR=/tmp",
        f"export HF_HOME={shlex.quote(str(cache_dir))}",
        "# Rust-backed multipart transfer. The dependency is declared in every",
        "# engine environment but does nothing unless this is set, and the",
        "# difference decides whether a large checkpoint fits inside a bounded",
        "# wall clock.",
        "export HF_HUB_ENABLE_HF_TRANSFER=1",
        "",
        f"MODEL_DIR={shlex.quote(str(model_dir))}",
    ]
    if profile.model.revision is not None:
        lines.append(f"REVISION={shlex.quote(profile.model.revision)}")
    lines += [
        "",
        'mkdir -p "$MODEL_DIR" "$HF_HOME"',
        # A completed download leaves the checkpoint read-only; reopen it for
        # the owner so a resumed or repeated transfer can write.
        'chmod -R u+w "$MODEL_DIR"',
        "",
        f'echo "[$(date)] Starting download for {profile.model.name}"',
        f'echo "  repo: {profile.model.hf_repo}"',
        'echo "  model dir: $MODEL_DIR"',
        'echo "  HF_HOME: $HF_HOME"',
        'echo "  node: $(hostname)"',
        "",
    ]
    if profile.model.revision is not None:
        # The pin is resolved before anything is fetched, through the same
        # client that performs the transfer, so the pin and the download cannot
        # disagree about what the repository publishes. Refusing here also
        # refuses the alternative outcome: a client given a revision the
        # repository does not publish follows the default stream where it can,
        # and a checkpoint pin that resolves elsewhere is worse than no pin.
        confirm_command = shlex.join(
            [
                hf_bin,
                "models",
                "info",
                profile.model.hf_repo,
                "--revision",
                _REVISION_TOKEN,
                "--expand",
                "sha",
            ]
        ).replace(_REVISION_TOKEN, '"$REVISION"')
        lines += [
            f'echo "[$(date)] Resolving {profile.model.hf_repo} at $REVISION"',
            f"if ! {confirm_command}; then",
            f'    echo "Error: refusing to download {profile.model.hf_repo} at'
            ' revision $REVISION" >&2',
            "    exit 1",
            "fi",
            "",
        ]
    lines += [
        download_command,
        "",
        'echo "[$(date)] Download finished, validating contents"',
        'if [[ ! -f "$MODEL_DIR/config.json" ]]; then',
        '    echo "Error: missing model config at $MODEL_DIR/config.json" >&2',
        "    exit 1",
        "fi",
        "",
        'du -sh "$MODEL_DIR"',
        # A finished checkpoint is hours of transfer and nothing writes to it
        # again, so it is closed against removal: a recursive delete cannot
        # unlink entries from a directory its owner may not write. The next
        # download of the same slug reopens it first (see the top of the
        # script), because a resumed transfer must write.
        'chmod -R a-w "$MODEL_DIR"',
        'echo "[$(date)] Download complete; $MODEL_DIR is now read-only"',
    ]
    script_body = "\n".join(lines)
    return "\n".join([*headers, "", script_body, ""])


def submit_script(script: str) -> str:
    """Submit a generated SLURM script to ``sbatch`` and return the job ID."""
    slurm_log_path("", ensure_directory=True)
    result = subprocess.run(
        ["sbatch", "--parsable"],
        input=script,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip() or "sbatch failed"
        raise RuntimeError(message)
    return result.stdout.strip().split(";", maxsplit=1)[0]
