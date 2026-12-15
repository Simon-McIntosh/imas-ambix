# Agent Guidelines — IMAS Ambix · GPU Serving & Model Deployment

Scoped to the `imas_ambix/agent/` sub-tree: the GPU server, SLURM access, the
`imas-ambix agent` CLI, model profiles, and serving. This file is read
automatically by agentic tools when working anywhere under `imas_ambix/agent/`.
Repo-wide rules (git workflow, plans, shared-cluster safety, and the `$ROOT`
main-checkout variable) live in the repo-root `AGENTS.md`. An operator's own
`~/.agents/AGENTS.md` applies in full where that file exists.

## 1. GPU Server Hardware

Node: 98dci4-gpu-0003 on the `betelgeuse` SLURM partition.

| Resource | Spec |
|----------|------|
| GPUs | 8× NVIDIA H200 NVL (143,771 MiB / 140.4 GB each) |
| NVLink | 18 links/GPU @ 26.562 GB/s (478 GB/s bidirectional per GPU) |
| CPU | 2× Intel Xeon 6530P (32 cores/socket, 64 total, HT off) |
| RAM | 1.5 TB (1,536 GB) |
| Local scratch | 5.9 TB NVMe at `/scratch_local` (ephemeral — cleared on reboot) |
| Shared storage | 1.5 PB GPFS at `/work/projects` (582 TB free) |
| Driver | NVIDIA 595.58.03, Compute Capability 9.0 |
| CUDA | 13.2.1 system-wide at `/usr/local/cuda/` |
| OS | RHEL 10.1, Linux 6.12, Python 3.12.12 |

### The P100 server: size each job to two cores per card (binding)

Node 98dci4-gpu-0002, partition `titan`: 8× Tesla P100 (16 GB each), 20 cores,
250 GB. It has no reservation and no group split, so the whole server is open
to any account. **Its cores run out before its cards do.** Twenty cores over
eight cards is two and a half per card, so a job that asks for four or six
cores with one card takes two or three cards' worth of the node.

Measured 2026-11-14: 4 of 8 cards allocated and every further submission
pending, with `AllocTRES=cpu=20,mem=176G,gres/gpu=4`. Three one-card jobs held
6, 4 and 4 cores; the embedding server held 2 with its card; the graph database
held 4 with no card.

| Request per card on `titan` | Value |
|---|---|
| `--cpus-per-task` | 2 |
| `--mem` | 24G at most |
| `--gres` | `gpu:1` |

At that size seven one-card jobs fit beside the embedding server and the graph
database (2 + 4 + 7 × 2 = 20 cores). A job that needs more cores than that for
one card belongs on the H200 or a CPU partition. A service that uses no card
takes cores the cards need, so it belongs on a CPU partition unless it must sit
beside the cards. Read the binding figure before concluding the server is
full:

```bash
scontrol show node 98dci4-gpu-0002
```

`AllocTRES` against `CfgTRES` shows which of cores, memory and cards ran out.

nova sends its titan work through `scripts/nova_lane/run.sh`, whose titan rung
defaults to `--cpus-per-task=2 --mem=24G`. Its `AGENTS.md` compute hierarchy
binds the same per-card size, along with a `--job-name` and explicit sizing on
any raw `sbatch --wrap`. The three 4-6-core jobs measured above were raw
`--wrap` submissions named `wrap`. Other repositories submitting to titan
follow the table above in the same way.

## 2. Access via SLURM

The node is split between groups via reservations + QoS:

**Group A (gpu_0003_grpA):**
- 4 GPUs, 30 cores (NUMA: cores 15-29, 47-61), 650 GB RAM
- Account: `grpa`
- Reservation: `gpu_0003_grpA`
- QoS: **do NOT pass `--qos`** — jobs then default to QOS `normal` (priority 1, **no GPU cap**). The
  `gpu_0003_grpa` QOS carries the 4-GPU cap (`gres/gpu=4` GrpTRES + `DenyOnLimit`); passing it
  explicitly is what limits you to 4 cards (and `QOSGrpGRES`-denies a 6/8-GPU request at submit).
  Under `normal` the only enforced per-group limit is the reservation's 30 CPU cores.

**We are authorised to use the full GPU server (all 8 H200 cards), and the reservation is ours to
utilise — use the free cards wherever possible (idle GPUs are capacity to use, not a cost to conserve).**
A single Group A submit under `normal` QOS bursts onto any free cards node-wide (the reservation reserves
only cores); `CUDA_VISIBLE_DEVICES` is remapped to `0..N`, so the job never knows which physical silicon
it is on. **Check `squeue` for the live state and request what is free:**
- **DSv4 down → all 8 cards are free → request them** (`--gres=gpu:8`).
- **DSv4 up → read `squeue` for its card count; do not trust any figure written here.**
  The serve was 2 cards before 2026-09-06, 4 cards through 2026-09-06, and **2 again
  from 2026-09-07** when the node filled and the lead moved it back. Three values in
  three days. The deployment is resized deliberately whenever load demands it, and
  **this document has now been wrong about the count twice** — including in a passage
  added to warn against exactly that. A written card count is a dated observation, not
  a fact about the system.
  A 6-card job coexisted with the 2-card serve on 2026-06-19, starting immediately on
  physical cards `0,1,2,3,6,7`. Keep DSv4 up only when it is actually serving; do not
  leave it occupying cards an active training campaign needs.

**Cores are the budget, and the serve's footprint is what the measurement lanes have
to fit around.** The reservation reserves **30 cores and no cards**, so cards are
node-wide under `normal` QOS while cores are the scarce, reserved quantity. Current
footprint, measured 2026-09-06:

| Serve topology | serve cores | serve cards | router | held of 30 | free |
|---|---|---|---|---|---|
| four-card (2026-09-06) | 12 | 4 | 2 | 14 | 16 |
| **two-card (2026-09-07)** | **8** | **2** | 2 | **10** | **20** |

**A serve sized larger than its topology needs starves the measurement lanes even
with cards sitting idle**, which is the failure this section exists to prevent — so
raise the serve's `cpus` only against a live reading, never to a round number. At the
four-card footprint, sixteen free cores was exactly two 8-core single-card jobs
(12 + 2 + 8 + 8 = 30); the two-card footprint leaves twenty, which is that plus a
4-core job.

Mechanism + the cooperative-yield watcher: `docs/gpu-preemptible-scheduling.html`.

**SLURM submission pattern (training run — request all free cards, normal QOS):**
```bash
sbatch --partition=betelgeuse \
       --reservation=gpu_0003_grpA \
       --account=grpa \
       --gres=gpu:8 \        # all 8 when DSv4 is down (check squeue); use gpu:6 to coexist if DSv4 is up
       --cpus-per-task=12 \   # PROBE with srun --test-only first; more cores free when DSv4 is down
       --mem=640G \
       your_script.sh        # do NOT pass --qos → defaults to normal → no 4-GPU cap
```

**CPU sizing — cores, not cards, bind concurrent work.** The Group A reservation
contains 30 cores. Two snapshots, both real, and the point is that they differ:
on **2026-09-01** the DeepSeek serve held 8 cores and a co-running CPU-only job
held 16, leaving at most 6 reserved cores, so a new 12-core serve could not be
admitted even while enough cards were free; on **2026-09-06** the serve holds 12
cores and the router 2, leaving 16. **The available core count is live workload
state, not a number to infer from the card count and not one to read out of this
document** — the figures here are dated examples of the principle, and the
current footprint is tabulated in §2 above from a reading taken the same day.
Size `--cpus-per-task` (and the DataLoader `num_workers`) to leave room for
co-running jobs. The GPU burst itself is unaffected under normal QOS, but free
cards do not imply that the reservation can admit the accompanying core request.

**Memory binds too, and `--mem=0` is an exclusive-node request in disguise.**
Measured 2026-09-06: a one-card, eight-core job sat in `Resources` while three
cards and sixteen group-A cores were free, because it requested
`mem=1500G` — the node's entire `RealMemory` of 1,536,000 MB. `--mem=0` reads
as "no limit" and means "reserve everything". Such a job **cannot start while
anyone else holds memory**, including group B, so on a shared node it
effectively never runs. Worse, it **head-of-line blocks**: a sensible 128G job
behind it showed `Priority`, not `Resources`, so nothing in the queue state
pointed at the real cause — `Resources` looks identical to genuine contention.

Size `--mem` to actual need, and check before blaming contention:

```bash
scontrol show job <id> | grep -oE 'ReqTRES=[^ ]*'                # mem near 1500G?
scontrol show node 98dci4-gpu-0003 | grep -E 'RealMemory|AllocMem'
```

A request above `RealMemory − AllocMem` cannot start now; one above
`RealMemory` less whatever group B routinely holds will effectively never start.

**Do NOT size from `srun --test-only` — it is inert on these reservations and
answers every request identically.** Measured 2026-09-05: against
`--reservation=gpu_0003_grpA` it reported a start time of exactly *now plus
seven days* for `--gres=gpu:4 --cpus-per-task=12`, for `gpu:2/12`, for `gpu:4/8`,
for `gpu:4/4` — and for a **one-core, no-GPU, 1 GB** request. A probe that
returns the same answer for a trivial request and a four-card one is measuring
nothing; the likely cause is the reservation's `IGNORE_JOBS` flag. Read
literally it says a serve cannot start for a week. It is wrong: the four-card
DSpark serve submitted minutes later started **immediately**. Dropping the
reservation to probe around it fails with `Access/permission denied`, so there
is no unreserved control either.

**Size from the live core ledger instead**, which is readable and correct:

```bash
scontrol show res gpu_0003_grpA | grep -E 'CoreCnt|CoreIDs'   # 30 cores, IDs 15-29,47-61
squeue -w 98dci4-gpu-0003 -o "%.10i %.9u %.18j %.4C %.8m %b %.22v"  # cores, memory, cards, reservation
```

Sum the `%C` column for jobs whose reservation is **grpA** and subtract from 30 —
group B's jobs run on their own 30 and do not draw on ours, so counting
node-wide `CPUAlloc` overstates what binds you. Then submit and watch: a job
pending on `Resources` is the real signal, and cancelling it is cheap.

**Design every training run for fast takedown (binding etiquette).** Preemption is OFF cluster-wide,
so SLURM cannot evict us — bursting onto cards 6–7 without a fast give-back makes us a bad neighbour to
Group B. Every run MUST be **resume-safe**: frequent checkpoints (`latest.pt`), a clean `SIGTERM` flush
(< 5 s), and checkpoint-resume on restart, so a `scancel` (or a cooperative `scontrol requeue`) costs
~nothing and frees the cards in seconds.

**Network access:**
- **GPU nodes** (betelgeuse): GPFS `/work/projects/imas_gpu/` **IS mounted and accessible** here — read/write
  the corpus, tokens, and checkpoints directly from the GPU job. The *only* thing missing is **outbound
  internet**, so model downloads and package installs must happen elsewhere; data I/O against `/work` does NOT.
- **Standard compute nodes** (sirius, rigel, etc.): Full outbound network AND access to `/work/projects/imas_gpu/`.
- **Login nodes**: Full network but NO access to `/work/projects/imas_gpu/` (requires `sdcc-imas_gpu` group).
- **Strategy**: Download models and install packages from standard compute nodes into shared GPFS; everything
  thereafter (encode, train, eval) reads/writes `/work` directly from the GPU nodes — no offload needed for I/O.

**SLURM workarounds:**
- `export TMPDIR=/scratch_local/$SLURM_JOB_ID && mkdir -p "$TMPDIR"` — default TMPDIR is broken on this node (on non-betelgeuse partitions like `sun` use `TMPDIR=/tmp`; `/scratch_local` only exists on betelgeuse)
- Use `srun` with the same flags for interactive jobs

## 2a. GPU node stability — not an agent concern (settled 2026-06-10)

`98dci4-gpu-0003` occasionally drains because of an **environmental,
node-level condition** — a kernel-driver / CXI-Slingshot-fabric / GPFS D-state
that occasionally fails to resolve within SLURM's `UnkillableStepTimeout`. It is
**outside user-space control and is not an agent concern.** Settled root cause +
the full test record: `docs/rca-node-drain-final-2026-06-03.html`; the actual
fix is admin-side (`docs/proposal-drain-auto-recovery.html`).

- **`scancel`, `SIGKILL`, and `#SBATCH --time` expiry are exonerated.** All were
  fired deliberately at live CUDA/NCCL workloads, repeatedly, and never drained
  the node. Use `scancel` and ordinary `--time` limits freely — they are the
  supported ways to stop a job.
- **Do NOT build drain-defence scaffolding.** The former STOP-FILE contract,
  never-`scancel` rule, three-layer time-limit rule, and "hardened sbatch
  header" defended against a mechanism that does not exist on this stack
  (16 deliberate, zero-drain reproduction attempts). They were removed
  2026-06-10; do not reintroduce them — in code, sbatch headers, or plans.
- **A drain is an SDCC/admin recovery** (GPU reset + `scontrol … state=resume`),
  not something to engineer around or treat as a code defect. If one recurs, log
  it to SDCC against the admin proposal.

Normal good practice that stands on its own merits — a clean `SIGTERM` for
lossless cancellation, in-process model-load-once for throughput, fail-fast on
missing offline assets, symmetric collectives — is covered in §2b. Keep it
because it is good code, **not** because of drains.

## 2b. Performant GPU code (in-process default)

**Principle:** GPU code in this repo runs in a **single long-lived process** that
loads the model once and processes many shots in a loop. Any pattern that
pays model-load cost per item — subprocess-per-shot, daemon-with-IPC, or
prefetch producer/consumer threads — is **PROHIBITED** for production code.
(Smoke tests and one-shot CLI tools are exempt.)

**Why — three measured regressions from this repo:**

1. **Corpus encode:** the legacy frame daemon deadlocked (prefetch
   producer/consumer hang, 2026-05-27) and delivered poor throughput.
   Replacing it with in-process `stream_encode.py`
   (torch `DataLoader`, bounded queues) yielded 308 fps/GPU peak and encoded
   4.02B tokens in ~7 h on a single GPU.
2. **Bench — subprocess-per-shot:** 100-shot rbb bench took **65 min** (job
   1208872) because `OpenMagvit2Tokenizer` spawned ~200 subprocesses, each
   reloading the VQModel. In-process `stream_worker.py` (job 1208918) ran the
   same 100 shots in **8 min 46 s** — ~55× speedup on the GPU phase, ~7.4×
   overall including CPU metrics.
3. **Fragility:** interim subprocess-per-shot bench (job 1208896) hit
   "Bus error (core dumped)" mid-run after a filesystem hiccup. The in-process
   run immediately after processed all 100 shots without incident.

**Canonical reference modules — copy these patterns:**

- `imas_ambix/data/stream_encode.py` — corpus encoder. Holds VQModel across
  all shots. torch `DataLoader` for shot loading. SIGTERM handler flushes async
  Zarr writers and tears down DataLoader workers cleanly on shutdown.
- `imas_ambix/bench/stream_worker.py` — bench encoder + decoder. Same
  hardening: SIGTERM handler sets a `STOP` flag, per-shot watchdog
  auto-tunes its timeout from the running median, `try/finally` releases
  model + calls `torch.cuda.empty_cache()`.

**Required of every new GPU-bound code path:**

- Model loaded **once** outside the per-item loop.
- `SIGTERM`/`SIGINT` handler sets a `STOP` flag and exits cleanly in < 5 s.
- Per-item watchdog that sets `STOP` on timeout rather than blocking forever.
- `try/finally` releasing the model + `torch.cuda.empty_cache()`.
- `torch.backends.cudnn.benchmark = False` + `torch.backends.cudnn.deterministic = True`
  for reproducibility (see root-cause comment in `stream_encode.py`).
- `torch.set_float32_matmul_precision("high")` + bf16 on CUDA (H200 tensor cores).

**Forbidden patterns:**

- `subprocess.run` / `subprocess.Popen` per shot to a worker that reloads the
  model. Model load is the dominant cost; this is never performant.
- A persistent worker daemon driven by named pipes / FIFOs / file-IPC. These
  have real deadlock failure modes (the 2026-05-27 prefetch hang) and offer
  no advantage over in-process now that `stream_encode.py` exists.
- Prefetch producer/consumer threads with unbounded queues. A failure in either
  thread wedges the other. Use the torch `DataLoader` worker pool with bounded
  queues instead.

**Tooling:**

- `imas-ambix tokenize bench --in-process` is the default. The `--no-in-process`
  flag is a debug escape hatch only.
- `scripts/slurm/bench_rbb.sbatch` always runs in-process.

## 3. Storage Paths

| Path | Purpose | Type | Size |
|------|---------|------|------|
| `/work/projects/imas_gpu/` | Shared project directory for GPU workloads | GPFS (persistent) | Shared 1.5 PB |
| `/work/projects/imas_gpu/agents/<slug>/model/` | Model weights per deployment | GPFS | — |
| `/work/projects/imas_gpu/agents/<slug>/.cache/` | HF download cache per deployment | GPFS | — |
| `~/.local/share/ambix/engine-envs/{vllm,sglang}/.venv/` | Per-user serving environment per engine | Home GPFS | — |
| `/scratch_local/` | Fast staging, ephemeral per-node | Local NVMe | 5.9 TB |

Engine versions are established by the serving-node setup verification log.
Do not infer readiness from files observed only on the network-enabled install
node.

The environment root is configured by `AMBIX_AGENT_ENGINE_ENV_ROOT`; its
default follows `XDG_DATA_HOME` or `~/.local/share`. Setup requires at least
32 GiB free by default, configurable with
`AMBIX_AGENT_ENGINE_ENV_MIN_FREE_GB`.

## 3a. Serving-interpreter compatibility (binding)

The generated serve script runs repository modules with the selected engine's
`SiteConfig.python_path(profile.engine.type)`, not the project interpreter. The
pin is the `requires-python` entry in
`imas_ambix/agent/envs/<engine>/pyproject.toml`; both serving environments
currently require `>=3.12,<3.13`. Read the selected environment's project file
as the authority. The repository root instead requires Python 3.14 and Ruff
targets `py314`, so whole-tree lint does not prove serving-node compatibility.

Every serve executes `imas_ambix.agent.registry` on the compute node. A vLLM
serve also loads `imas_ambix.agent.vllm_catalog` and
`imas_ambix.agent.vllm_think_marker` as middleware, and a generated router starts
`imas_ambix.cli` under the vLLM interpreter. Any imported repository module must
therefore parse at the serving environment's lower bound: newer syntax is a hard
failure at import time, before the endpoint can start.

The incompatibility has recurred three times as an unparenthesized exception
tuple. Python 3.14 accepts the first form; the serving interpreter requires the
second:

```python
# Incorrect for the serving interpreter
except OSError, TypeError, ValueError:

# Correct across both interpreters
except (OSError, TypeError, ValueError):
```

Check the package grammar before committing:

```bash
uv run pytest tests/test_agent_serve_registry.py \
  -k 'agent_package_modules_parse_with_serving_python or serving_python_guard_rejects_unparenthesized_exception_tuple' -q
```

## 3b. Live endpoints — what to point a client at

Two services, two different shapes. Both are **keyless** and both are reached
**directly** from login and standard compute nodes (measured: compute node to
each port, open). There is no SSH tunnel — port-forwarding to a compute node is
administratively prohibited.

| Service | Origin | Shape | Owner |
|---|---|---|---|
| **LLM serving — point every consumer here** | **`http://98dci4-gpu-0003:18802`** (the router) | OpenAI **and** Anthropic native | `imas-ambix agent router` |
| LLM serving — one engine, internal | `http://98dci4-gpu-0003:<profile port>` | same | `imas-ambix agent serve` |
| Text embeddings | `http://98dci4-gpu-0002:18765` | custom, **not** OpenAI-shaped | imas-codex |

**Rotate a serve through `restart`, after announcing the cycle to its users.**

```bash
imas-ambix agent restart deepseek-v4-1-flash --reason "apply serving settings"
```

The default `--mode auto` overlaps only when the running router advertises
`held-registrations` and the node-wide ledger has room for the replacement's
cards, host memory and reservation cores. Other users' allocations count. The
replacement starts on a free port with its registration held, generates a real
completion, then releases its hold. A completion through the router must name
the replacement in `x-ambix-upstream`. The command then polls the old engine's
own running-request gauge until a successful scrape reads zero, before cancelling
that job by id and republishing the endpoint document. Missing or failed scrapes
never count as zero. The drain is bounded at ten minutes; expiry cancels the old
job anyway, warns that in-flight requests may have been cut, and records the
possible cut in `lane-cycles.jsonl`. A pending replacement is cancelled
after 120 seconds; auto then uses the paused cycle.

Use `--mode overlap` to require that path and refuse if it is unavailable, or
`--mode pause` to require the bounded paused cycle with saved-script rollback.
A router without the feature header makes auto choose pause; deploying hold
support therefore requires one router restart under the
[lane-cycle runbook](../../ops/lane-cycle/AGENTS.md). During an overlap,
`shutdown <profile>` refuses to cancel two matching jobs unless `--all` is
supplied, which deliberately cancels all Ambix jobs.

**The serve registry lives in the operator's state home, not in the project
tree.** A serve registers itself in `~/.local/state/ambix/serve-registry`
(`$XDG_STATE_HOME` when set), the router publishes from it, and the CLI reads
it back — one directory, resolved once by
`imas_ambix.agent.registry.registration_directory`. It used to sit beside the
model store under `base_dir`, and reclaiming that tree deleted it without any
caller noticing; the next publish then found nothing to name and replaced a
document naming a live engine with an empty one. It is operator state, so it
belongs with the rest of the operator state, and a launcher generated before
the move must be regenerated (`imas-ambix agent serve --dry-run` shows the
`_REGISTRY_DIR` it now writes).

**A publish that finds an empty registry while a serve job is running keeps the
document it would have erased.** An empty read is what a lost registry looks
like, not evidence that nothing is served, so `registry publish` keeps the
existing document and reports the reason on stderr. Only an allocation that
removes its own record and republishes (`--released-job-id`) is entitled to an
empty result.

**Read the router's address from the endpoint document; do not hard-code it.**
The router's job writes its own host and port into `routing_origins` in
`~/public/imas-ambix/endpoints.json` when it starts answering and when it
exits, and `imas_ambix.agent.registry.published_router_origin(path)` returns it
as an origin. The address in the table above is where the router runs today,
pinned to the GPU server; it moves to a `rigel` node once every consumer
follows the published entry ([lane-cycle runbook](../../ops/lane-cycle/AGENTS.md)).
A consumer holding the literal address breaks on that move.

**Never configure a consumer against a serve port. Use the router, always.**
A serve port belongs to one profile at one topology, and **the deployment is
rotated deliberately** — four cards to two and back within a day is normal, and
each topology has its own declared port (`deepseek-v4-flash` 18800,
`deepseek-v4-flash-2x` 18809). A consumer pinned to a serve port therefore
breaks on every rotation, silently, at a moment nobody associates with its own
work.

**Measured 2026-09-07, and this table caused it.** An earlier version of this row
gave `:18800` as the LLM-serving origin under the heading "what to point a client
at". A consuming repository configured `api-base` against it, the deployment
rotated to two cards on 18809, and that consumer was down for hours — its
generation gate treats an unreachable compose endpoint as fatal to the *whole*
run, so unrelated pools refused to start and thirteen sources sat parked while
the model was in fact serving normally the whole time. **The router existed and
was answering throughout.**

The router relays both dialects (`/v1/models`, `/v1/chat/completions`,
`/v1/messages`), discovers upstreams itself, and prefers the widest topology when
several serve one release — so a rotation, an overlap, and a cutover are all
invisible to anything holding the router address.

The serve port is a `SiteConfig` default (`AMBIX_AGENT_PORT`), so a second
concurrent model is served on a **different port on the same host**. One vLLM
process serves one model, so the origin above is one model's catalog, not the
site's. `imas-ambix agent status` lists every live route with its port; `clive
--list` lists what a consumer can select.

**Service level:** the LLM endpoint is a group-sized, best-effort service for
the storage group. It runs on spare cards with no reserved floor, so a serve may
be cancelled when a training campaign needs the node. Admission limits and the
bounded queue are sized for a handful of concurrent consumers, not a published
cluster-wide wait. Widening the audience later requires a larger card budget and
a reserved floor; it does not require a different endpoint or routing design.

**LLM serving — paths that exist on the engine:**

```bash
# 18802 is the ROUTER — the address every consumer should hold
curl http://98dci4-gpu-0003:18802/v1/models                  # catalog + ambix metadata
curl http://98dci4-gpu-0003:18802/v1/messages       -d @body  # Anthropic native, SSE-capable
curl http://98dci4-gpu-0003:18802/v1/messages/count_tokens -d @body
curl http://98dci4-gpu-0003:18802/v1/chat/completions -d @body # OpenAI
```

The Anthropic surface is complete — streaming emits real `thinking` content
blocks and tool definitions are accepted — which is why a consumer points
`ANTHROPIC_BASE_URL` straight at the origin and needs no translating proxy.

**The model id is the profile's `served_name`, not its slug:**

| Profile slug | Model id a client sends |
|---|---|
| `deepseek-v4-flash`, `deepseek-v4-flash-2x` | `deepseek-v4-flash` |
| `glm-5-2`, `glm-5-2` INT4 variants | `glm-5.2` |
| `glm-5-3`, `glm-5-3` FP8 variant | `glm-5.3` |
| `minimax-m2-7` | `minimax-m2.7` |
| `minimax-m3` | `minimax-m3` |

One release keeps one client-visible name across every card count, so a
consumer never has to know which node size answered.

**Embeddings — a different API, so do not send it OpenAI requests:**

```bash
curl http://98dci4-gpu-0002:18765/health                       # 200 when ready
curl http://98dci4-gpu-0002:18765/info                         # model, device, dims, stats
curl http://98dci4-gpu-0002:18765/embed -H 'Content-Type: application/json' \
     -d '{"texts":["plasma current"]}'                          # -> {"embeddings":[[...]]}
```

Paths are `/embed`, `/health`, `/info`, `/workers` — there is **no `/v1/`
prefix** and no `/v1/embeddings`. Qwen3-Embedding-0.6B on a P100, native
dimension 1024 reduced to 256 on output, L2-normalised.

**Auth:** a serve is open unless launched with `--auth` (§4). Where a key IS
enforced it is `AMBIX_AGENT_API_KEY` in the one credentials file under the
operator's home, `~/.config/ambix/credentials`, and the engine accepts it
**only** as `Authorization: Bearer` — never `x-api-key`. The file is resolved by
`SiteConfig.api_key_file` so the serve, router and proxy helper all read the
same path.

- **The file is mode 600 and nothing else is accepted.** A credentials file
  readable or writable by group or other is refused by name and mode before a
  job is submitted; the generated proxy helper applies the same rule at service
  start. `imas-ambix agent key --rotate` creates it with the right mode.
- **No credentials file is read from the shared project directory.** That tree
  is group-writable and is reclaimed as a whole, so a key kept there goes with
  it and the restart that follows has nothing to authenticate with. Placing one
  at `<base_dir>/agents/.env` has no effect.
- **A launch that asks the engine to enforce a key refuses an absent one before
  it submits**, naming the key and the file. The refusal costs nothing; a job
  that started without its key would surface later as an engine that is not
  authenticated at all.

## 3c. Concurrency on the local lane — one global generation gate, then the engine scheduler

**The router globally bounds generation at the measured throughput knee.** One
FIFO covers every consumer together, with no host, user-agent or per-consumer
identity. FIFO order begins after the request body has named a model and catalog
resolution has selected its upstream; it is not arrival order at the router.
`router-gate.json` beside `lane.json` carries `width` and
`wait_seconds`; the running router refreshes it at most once per second, so an
operator can retune the width without a restart. The absent-file defaults are
12 in flight and a 300-second wait, width 0 disables admission, and an expired
wait returns Anthropic HTTP 529 with a fixed five-second `Retry-After`. Catalog,
and `count_tokens` requests bypass the gate because they consume no decode width;
the router exposes no health route. The lane document publishes the router's
width, in-flight count and FIFO depth beside the engine's own counters.

**The engine remains the scheduler inside the admitted batch.** vLLM and SGLang
still own continuous batching, KV accounting, their internal waiting queues and
preemption under pressure. The router gate does not predict KV use or order work
by prompt shape; it prevents arrivals beyond the measured aggregate-throughput
peak from joining the running generation set and slowing every stream already
there. The connector's separate file-descriptor ceiling remains 2048.

**The retired per-consumer filter is not the global gate.** A per-consumer
admission filter lived in the router until 2026-09-14 with a ceiling of two in
flight and four queued, keyed on client host joined with user-agent. Every
harness process on one login node therefore resolved to a single bucket, so a
whole fleet shared six request slots. Measured over a live afternoon: 402 of
1,075 requests refused, **37.4%**, of which 252 were queue timeouts that each
burned 30 seconds before failing — while the engine sat at **0.0% KV occupancy**
with a 1024-sequence ceiling. Eight concurrent completions ran at **872 tok/s**
direct against **110 tok/s** through the shared bucket.

**The retired ceiling was not the configured one, and nothing said so.** The
filter had been deliberately set to sixteen in flight and forty-eight queued,
while the measured router was running code defaults of two and four. Eight
concurrent requests from one consumer returned 6 x 200 and 2 x 429 in both
repeats, exactly `2 + 4`. The launch command supplied the value, so omitting one
flag silently produced a router four times tighter than the configuration under
discussion. The current global gate instead reads one operator file at run time
and publishes the value in force.

**A limit that lives only in an invocation will eventually be launched without
it.** There was no log line, no warning, and nothing in the published document
recording which value was in force. Prefer a configured default in code that a
launch can raise, over a launch argument that a launch can forget; and where a
bound matters, publish the value in force rather than leaving it inferable only
from behaviour.

**The retired filter's worst failure was not the throughput.** A worker that exhausted its
context tried to compact, and the compaction request was refused by the queue —
so a recoverable condition became a dead run, reported as `Prompt is too long —
automatic compaction failed`. That message is true, is actionable, and points at
node sizing rather than at the filter. The global gate avoids that identity
collapse, waits up to five minutes rather than thirty seconds, and gives a
timed-out client a short retry hint rather than holding it beyond the expected
client request timeout.

**Transport capacity is not decode admission.** `RouterApp` sets an explicit
`TCPConnector(limit=2048)`, far above the global generation width, so file
descriptors do not become a second invisible queue.

**Deleting a limit does not remove it — it inherits the library's, which is
lower and invisible.** `aiohttp.ClientSession` with no explicit connector
defaults to **100** concurrent connections. Removing an explicit ceiling of 110
would therefore have landed on 100, reproduced the symptom with no code left to
blame, and sent the next investigator to measure the same wall with the
admission filter already gone. Nothing logs it and no status code reports it;
the queue simply forms inside the relay. Two sessions independently named this
as the finding most likely to be rediscovered painfully.

The rule generalises past this router and is worth applying whenever a bound is
removed: **name the replacement ceiling explicitly, even when the intent is to
have none.** An unset limit is not the absence of a limit, it is a limit chosen
by somebody else, at a value nobody in this repository decided and no reader
can see. Search the client library for its defaults before concluding that a
removal removed anything.

**The operational ceiling is activation memory, not the sequence cap — and at
the right memory split there is no crash edge in the operational range at all.**
Measured 2026-09-14 on the four-card V4-Flash serve by walking concurrency until
it broke, at two values of `mem_fraction_static`:

| concurrent short requests | at 0.92 | at 0.85 |
|---|---|---|
| 128 | 128/128, 1,451 tok/s | 128/128, **2,483 tok/s** |
| 256 | **every request HTTP 500; EngineCore dead, endpoint gone** | 256/256, 2,954 tok/s |
| 512 | — | 512/512, 3,231 tok/s |
| 768 | — | 768/768, 3,802 tok/s |
| 1024 | — | 1024/1024, 3,683 tok/s |
| 1536 | — | 1536/1536, **4,789 tok/s** |

At 0.92 the engine reached 141 running and died on `CUDA out of memory. Tried to
allocate 1.51 GiB ... 1.19 GiB is free`, with **KV occupancy at 7.3%**. At 0.85
no edge was found to 1536: engine peak **1023 running, 439 waiting, KV 53.0%,
zero preemptions**. Above `max_num_seqs = 1024` it queues, which is the correct
behaviour and not a failure.

**What kills it is the allocation that lives OUTSIDE `mem_fraction_static`.**
The fused-MoE workspace is allocated lazily at generation and scales with
concurrency, so free memory after startup is not the margin. At 0.92 the split
was wrong for this workload: 70.01 GiB per card of KV pool running at 3-7%
occupancy, while the engine died wanting 1.5 GiB of activation space. Lowering
the fraction to 0.85 returned ~9.8 GiB per card to that workspace and still left
60.22 GiB of KV (2,200,283 tokens), far beyond the observed working set.

**The oversized pool was costing throughput everywhere, not only at the edge.**
The same 128 concurrent requests went from 1,451 to 2,483 tok/s — 1.7x — purely
from the memory split. So a pool sized past the working set is not free
insurance; it is paid for in tokens per second at every width. Size the pool to
the measured working set and give the remainder to the workspace.

**Quote that 1.7x only with its operating point.** It is `mem_fraction_static =
0.85` on four H200 cards yielding a **2,200,283-token** KV pool, against a
working set under a tenth of it. Without the pool figure beside it, 0.85 reads as
a tuning preference that a later reader may nudge; with it, the number is a
measured operating point and moving it is a decision about a quantity somebody
measured.

**Failure at the edge is not graceful, which is why a ceiling probe needs a
disposable job.** At 0.92 there was no backpressure, no queueing and no 429 —
the API server failed to serialise its own error (`ValidationError` on
`ChatCompletionStreamResponse`) and shut down, taking every in-flight request
with it. That ladder was run against a serve a live fleet was using and killed
four of its workers, one holding 4.6M tokens over 65 turns with no commits.
**Bisect a ceiling on a serve nobody needs.** The reasoning that permitted it is
worth naming because it is seductive rather than careless: the engine queues
rather than refuses, which was true at every width tested and false at the next
one. *True at every width I have tested* is not *true at every width I am about
to test*.

**The short-request ceiling is NOT the agent-session ceiling, and the gap is two
orders of magnitude.** The ladder above used 200-token completions, which barely
touch the KV pool — 26 concurrent sat at 3.4% occupancy. Real agent traffic is
about a hundred times heavier per request, so the ladder establishes that
nothing breaks and says nothing about how many real sessions fit.

**The fleet ceiling is a function, not a constant. Write down the arithmetic,
never one of its answers:**

    requests  =  KV pool tokens  /  mean working context per request
    sessions  =  requests  /  requests-per-live-run

Both denominators move with the node mix, so any single figure is wrong the next
time it changes. Two measurements from the same serve on the same afternoon,
which bracket the range rather than disagreeing:

| observed | mean context | ceiling in requests | in live runs |
|---|---|---|---|
| Running 10-11 at KV 44-48% | ~89,000-105,000 | ~21-25 | — |
| Running 10 at KV 26.7%, 12 live runs | ~58,800 | ~37 | ~45 at 0.83 req/run |

The operationally useful form is the order of magnitude: **tens of sessions, not
thousands.** Re-derive from `Running` against KV occupancy whenever the pool
size or the working context length changes.

**Do not impose a per-session seat cap. There is no evidenced one, and seats are
the wrong unit.** The lane is one shared engine, so the only quantity that means
anything is **tokens resident in the shared KV pool**, and a per-session
allowance cannot be converted into it without knowing every other session's
working context. Five sessions each holding to "six" is not a policy — it is
either 30 sessions or 6, nobody can tell which, and no counter anywhere records
the intent. That is the deleted admission filter reappearing as social
convention, with strictly worse properties: unlogged, unenforced, and invisible
to the engine it claims to protect.

**What the data actually supports, as of 2026-09-14:** nothing has been observed
to bind. Peak KV occupancy ever recorded is **53.0%**, `num_preemptions_total`
has never left **0**, and sustained `Waiting` above zero has never been seen
under real traffic. Live mixed load across four projects has run at 8-11
concurrent sessions at 27-48% occupancy without touching anything. **The binding
point is unmeasured**, so any seat number — six, twenty-five, forty-five — is an
extrapolation wearing the costume of a limit.

**So the instruction to a fleet is not a number, it is an instrument.** Dispatch
to the width your dependency graph actually offers, and read the engine rather
than a quota:

| read | means |
|---|---|
| `Waiting` sustained above 0 across several polls | the scheduler is queueing; a single-poll wait is granularity, not pressure |
| KV occupancy trending toward 100% | the pool is the constraint; re-derive the arithmetic above |
| `num_preemptions_total` rising | saturated — recomputing, and the lane is silently slowing |

Until one of those moves, the lane is not the limit and a self-imposed cap is
costing throughput for no measured reason. If one of them does move, it is a
global signal and the response is a global one, negotiated across the sessions
sharing the lane — not a number each invents alone.

**`process_alive: false` does not mean a worker died.** A node that submits a
SLURM job and ends its turn by design reads exactly like a dead one. Measured
2026-09-14: a run flagged `blocked` with a dead process and an eight-hour-old
dispatch stamp turned out to have been **resumed fourteen times**, with fourteen
commits on its worktree, parked on a GPU job its coordinator was watching. The
dispatch stamp is when the run started, not when it last did work.

So before treating a dead process as a casualty, ask whether its manifest names
a job under blockers and whether anyone holds a watch on it. This one runs
*against* the headroom bias above — it reports worse than reality rather than
better — which is why it needs stating separately rather than folding into the
same prior. **A pattern that absorbs its counterexamples stops being evidence
and becomes a lens.**

**Commits beyond the base outrank any classification. A run whose worktree
carries them was never abandoned.** That fact lives in git and survives every
manifest format, which no parsed status field does. Measured 2026-09-14: a run
classified `abandoned` had in fact **completed cleanly** — terminal record
`stop_reason end_turn`, a 5,805-byte manifest reading `status: complete`, a gate
of 84 passed before and 90 after, two commits, clean tree. It went on to promote
and merge with an independent review of 97/100.

It read `abandoned` because its manifest put the status on its own line and the
parser continues a value across following lines containing a colon-space, so it
swallowed the commit lines — and having swallowed those, parsed `commits` to
empty as well. **One defect took both fields**, so a detector comparing two
fields for disagreement sees none. A sibling run in the same session wrote a
perfectly complete manifest in markdown headings instead of colon lines: every
required field present in the document, every one absent from the parse.

The lesson is narrower than "read the contents". **Gathering the disconfirming
evidence is not the same as acting on it.** The commits-ahead count was in hand,
was correctly described as the recoverable case, and the classifier's label was
believed anyway — so the advice given was `resume` where the evidence supported
`reconcile`, which would have restarted a worker that had already delivered.

**The field distinguishes four different states and names none of them.** A
worker with no live process may have finished, parked deliberately, committed
and then died, or genuinely failed. Measured across one day: every `abandoned`
run had either committed cleanly or produced nothing, and nineteen SLURM parks
were recorded with zero uses of any declared-wait field — so a parked run and a
dead one are indistinguishable from the outside, in both directions. A
coordinator misreads a healthy parked node as a casualty; an owner fails to wake
one that was waiting. The durable fix is for a run to declare the job it waits
on and for the follower to probe it, rather than for every reader to learn this.

**Pair from run ids and `date -u`, never from a rendered pane or a scheduler
quote.** At least two display surfaces on this workstation print LOCAL time and
neither labels it: SLURM's `squeue`/`sacct` output, and the crew follower's
ticker pane. Local is CEST, so a timestamp read off either and quoted with a `Z`
is two hours adrift. Run ids of the form `r-YYYYMMDDTHHMMSS...` are UTC by
construction and pair safely with an engine counter.

Two sessions independently quoted a local time as `Z` within an hour, from the
two different surfaces, and in both cases the beats that mattered were sound
because they came from `date -u`. **The cost of guessing is a pairing error that
does not look like a zone error — it looks like a real two-hour discrepancy
between a run and an engine counter**, which is precisely the kind of artefact
someone will then try to explain.

**EVERY measurement error found on this lane runs toward APPARENT HEADROOM.**
Three independent instances, none of which has ever flattered the lane in the
direction of caution:

| error | direction |
|---|---|
| a reading taken mid-settle | budget ~8x too generous |
| a parser returning low utilisation on an unrecognised shape | looks idle |
| a figure carrying an inherited denominator | looks under-used |

Treat that as the prior when reading anything here: **when a lane figure and
your instinct disagree, the figure is more likely to be optimistic than your
instinct is to be paranoid.** A fourth instance should be assumed to exist and
be looked for, rather than waited for.

**Which is why a coordinator should size to its dependency graph rather than to
the lane's figure — and that is not conservatism.** The graph's width is
refused by a validator that has never been wrong in either direction; the lane's
headroom is the one quantity that has been wrong in the same direction every
time anyone checked it. Sizing to the graph is preferring the instrument that has
not yet lied.

**The ramp's own answer, measured 2026-09-14 with explicit authorisation to
crash the serve.** Three coordinators tried to saturate the lane and could not:

| coordinator | width offered | why |
|---|---|---|
| one | 0 | sprint scope complete; nothing dispatchable without manufacturing it |
| another | 0 more | every file in the closure claimed by a live node |
| a third | 2 running | `recovery.py` in three pending sections, `ticker.py` in two |
| a fourth | 0 more | every ready node touches a file the live work holds, or depends on its result |

The fourth had one node it *could* have cut — a docs-only evidence update — and
declined on the grounds that it would be filler rather than load. That judgement
is what makes the other four figures trustworthy: a fleet that will not
manufacture work to fill a lane is a fleet whose reported width means
something.

The middle one attempted a real dispatch and was **refused by the scope
validator**, not by policy or caution: `write scope 'reckon/_backends.py'
conflicts with live claim held by run 'lane-account-reading'`. The lane at that
moment reported `headroom 16`, `waiting 0`, `preemptions 0`, and would have
taken the work without noticing.

**Graph width is not fixed — it is a property of how the work is CUT, and that
is the only lever anyone found today that actually moved it.** A fifth
coordinator had reported everything downstream serialising on a single `docs/`
write scope, one node at a time. It then re-partitioned an exhaustive
plan-surface triage **by row ranges over a generated inventory** rather than by
subject: every worker reads all 209 rows and disposes only its own range,
writing to its own report file. One serial write scope became five parallel
read-only ones, and the coverage is exhaustive by construction rather than by
trust, because a merge node verifies the tiling by count. It then widened by two
more where it previously had none.

So "the graph binds" is a diagnosis, not a dead end. When width is the
constraint, the question is whether the work can be cut along a different axis —
**partition by a mechanical index over a generated inventory, not by subject** —
and the test of a good cut is that coverage is checkable by arithmetic instead of
by reading.

**But some work admits no such cut, and forcing one is the filler failure in a
better costume.** The distinction is in the shape of the work, not in the
coordinator's ingenuity:

| shape | tiles? | why |
|---|---|---|
| exhaustive disposal over a generated list | **yes** | the index already exists and coverage is verifiable by count |
| feature implementation against named seams | **no** | each change is one coherent edit to one file |

Measured the same afternoon: a coordinator asked whether its closure could be
re-cut answered no and gave the reason. Its remaining work was six distinct
behaviours in six distinct modules — a floor in one guard, a denominator in one
reading, a marker in one view, a grouping in one schema, a meter, its captures.
There was no inventory to tile, and splitting any of them by line range would
have produced two workers writing one file, which is precisely what the scope
validator exists to prevent.

**So never read "re-partition by index" as a general remedy.** A coordinator who
manufactures an index to satisfy it has invented filler with better paperwork.
Ask whether the index already exists; if it has to be created to justify the
split, the work is the shape that does not widen.

**Check the roster before concluding anything about the lane — it binds first
and looks nothing alike.** Two dispatches in that widening were refused for
member reasons, not lane reasons: `--local` resolves backend `clive`, and a
member declaring a different harness is refused against it, so free members were
unusable until new ones were registered. A third was refused because its member
already held an in-flight run — members serialise. **Registered members of the
matching harness is a distinct ceiling below both the graph and the lane**, it is
a one-line registration to lift, and a refusal there resembles a capacity limit
closely enough to be mistaken for one. Exhaust it first; it is the cheapest of
the three.

**A refusal inside a batch of successes leaves no trace in a transition stream.**
The follower showed only the dispatches that launched; the refused ones were
invisible and were caught only by inspecting each dispatch result individually.
This is the discriminate-on-the-event rule applied to a stream that reports
arrivals rather than outcomes — a count of what started is not a count of what
was asked for.

So the binding constraint on this workstation is neither KV, nor admission, nor
preemption: it is **the number of independent units of work a dependency graph
offers at a given moment**, because two workers must never write one file. That
is a property of the plan. No lifted ceiling, no deleted filter and no memory
split moves it, and three sessions working in good faith could not fill a lane
none of them could saturate.

**The budget collapses in the first minute after a wave dispatches, so the
worst moment to read it is immediately after dispatching.** Measured 2026-09-14
across three consecutive 30-second samples with `running` unchanged at 19:

| sample | mean context | budget | headroom |
|---|---|---|---|
| 16:21:21Z | 15,586 | 141 | 122 |
| 16:21:51Z | ~62,865 | 35 | 16 |
| 16:22:21Z | 73,121 | 30 | 14 |

Nothing joined or left. The same nineteen requests went from their first tokens
to their real working context, and the budget fell by a factor of five in thirty
seconds. A freshly dispatched worker's first request carries almost no context,
so a reading taken right after a dispatch catches the fleet at its lightest and
reports a figure roughly eight times too generous — **at exactly the moment a
coordinator would naturally take it**, and on the strength of which they would
dispatch again. Prefer a reading taken BEFORE a dispatch to one taken after, and
treat any reading on a just-widened fleet as provisional until it settles.

**Read `lane_headroom` from `reckon flight`, never `headroom` from
`crew preflight` — they are different quantities sharing a word.** Measured
2026-09-15, both for the same backend at the same moment:

| surface | field | value | what it means |
|---|---|---|---|
| `reckon flight` | `availability.clive.lane_headroom` | **131** | KV-pool headroom, from the lane document, 14.6 s old |
| `crew preflight` | `state.headroom` | `"unknown"` | quota and rate-limit position, from the ledger |

Preflight's figure is correctly `unknown` for a local unmetered lane — it emits
no rate-limit events and never will — and its `observed_at` legitimately predates
the serve restart, because nothing has written such an event. It is not stale and
not broken; it answers a question that does not apply to this backend. A
coordinator that reads it concludes the lane figure does not exist.

`flight` is a read command, so it is consultable **before** a dispatch. That
distinction matters: a figure recorded on a run after the fact tells the next
reader what the lane was like, while sizing a wave needs it beforehand.

**This is the fourth field this deployment has that answers a different question
from the one its name invites** — alongside `kv_cache_usage_perc` counting cached
blocks as free, `process_alive` conflating four states, and the engine's
`block_size` reporting a post-layout minimum under a configuration field's name.
In every case the number was true and answered a question nobody had asked.
**A field name is not a specification: read what wrote it before acting on it.**

**Pair an engine counter only with a WORKSTATION-WIDE run count.** The engine
counts every fleet on the lane, so a per-project count paired against it
inflates the ratio by however many other projects are running. Measured
2026-09-14: reckon's own five runs against `Running: 10` gives 1.43, which reads
as "above the band" and is meaningless — the twelve live runs at that instant
were four nova, five reckon, two more reckon and one imas-codex. **A ratio above
1.0 is the tell**, since it requires one turn issuing several concurrent
requests; treat it as a pairing error until proven otherwise.

**`kv_offloading_size` on this engine and model writes and never reads. Do not
enable it without checking both counters.** Measured 2026-09-15 over 63 minutes
at load:

    vllm:kv_offload_total_bytes_total  GPU_to_CPU   24.1 TB   857.9 s transfer time
    vllm:kv_offload_total_bytes_total  CPU_to_GPU    0 bytes    0.0 s, every latency bucket 0

Not a low restore rate — **zero restores, and zero time**, so nothing has entered
the read path even to be slow. Every evicted prefix is written to host RAM at
full rate and then recomputed through 284B parameters anyway. The connector loads
on all four ranks, `kv_role` is `kv_both` by construction rather than
configuration, and the per-request `skip_reading_prefix_cache` applies only to
`prompt_logprobs` requests, so none of those is the cause.

**The cost is not neutral:** 128 GiB of host RAM held, and 858 s of transfer time
in a 3,780 s window, for a store nothing reads.

Two candidates remain and reading more source did not separate them: a
self-sustaining eviction trap — the buffer turns over in about 56 s against turn
gaps of 54 s and longer, `_maximal_prefix_lookup` walks from chunk 0, chunk 0 is
always the first evicted, and because the lookup then fails the store is never
accessed and chunk 0 is never refreshed — or a structural block in the read path
for this model's hybrid attention. Both were later refuted by counters that were
readable the whole time: `cpu_cache_usage_perc` at 17.8% kills the eviction trap
because the buffer never filled, and 819 lookup-delay samples kill the
structural block because the path is taken and misses. **The instrument that
separates them is debug logging on the offloading scheduler, not another
hypothesis**, and reaching for the logger earlier would have been cheaper than
three rounds of source reading.

**The general rule: a feature that reports work done is not reporting work
useful.** The write counter climbing at 28 GB/s reads as healthy activity, and
was the strongest possible evidence that something was wrong.

**Read `External prefix cache hit rate` from the serve log — it IS this store's
hit rate, and no counter arithmetic is needed.** It sits on the same throughput
line as the ordinary hit rate:

```
Prefix cache hit rate: 24.1%, External prefix cache hit rate: 0.0%
```

Three sessions derived that second figure from transferred bytes across two days
while the engine printed it once a logging interval. Before deriving a quantity
from counters, grep the log for a line that states it.

**The buffer is a FILE IN `/dev/shm`, so its ceiling is that tmpfs and not the
job's `--mem`.** Measured 2026-09-15: a 768 GiB request inside a 1000G job died
at KV-connector init with `Insufficient space in /dev/shm: 786431 MiB required,
591923 MiB free`. The tmpfs is 756 GiB — half of RAM, as tmpfs defaults — so
that value was unsatisfiable at any `--mem`, and reading the flag as ordinary
memory is what let an impossible number look generous. All four ranks share ONE
mmap, so the size is a node total rather than per-rank.

**A cancelled serve leaves its whole buffer behind, and the failure then lands
one restart later on an innocent job.** A 128 GiB file from a `scancel`ed serve
was still resident with no process mapping it; the node is not rebooted between
serves, so nothing else reclaims it. The generated serve script now sweeps
orphaned `vllm_offload_*.mmap` files at launch, scoped by ownership and by
whether anything still maps the file so a concurrently serving profile is
untouched. Without that sweep each restart consumes its buffer permanently and
the *next* one fails for a reason that has nothing to do with it.

**The group structure IS partially exposed, on the connector-creation line:**

```
KV offloading: EAGLE/MTP draft attention groups [2] detected.
The trailing chunk of these groups will be excluded from offloading due to
volatility.
```

So index 2 exists — at least three groups — and the speculative-decode group is
partially excluded from offloading, which a plain `size / group_count` division
does not model. The total is still not printed, so that arithmetic is a bound
and not a figure. This is the fourth quantity on this deployment recorded as
"not exposed" that turned out to be printed somewhere nobody had read.

**A reading taken in the first minutes of a serve is measuring the warm-up, not
the system.** Three figures were reported as findings on 2026-09-15 and all
three dissolved:

| reported | what it was |
|---|---|
| 859,833 queries against **8** external lookups — "a different regime" | ninety seconds later, 2,501,521 against 1,972,113 |
| resident store **pinned at 22.8 GiB** across a 4x size change | a coincidence of timing; a four-sample trajectory showed oscillation near zero |
| external hit rate **0.07%** | cumulative since engine start; the windowed figure was **2.28%**, thirtyfold higher |

The last one is the trap worth naming, because every counter here is cumulative
since the engine started and there is no other form on offer. A store that was
cold for the opening stretch has every one of those queries in its denominator
forever, so **a cumulative figure understates current behaviour by however much
warm-up it contains** — and it never stops doing so, it only dilutes. Three
sessions each voided somebody else's cumulative comparison and then carried
their own into a decision. Take a windowed delta at a stated concurrency, or do
not quote a rate.

**Two points cannot separate a plateau from a transient.** The 22.8 GiB reading
was the most convincing wrong result of the day precisely because two
independent readings agreed to within 30 MiB across a fourfold configuration
change. Nothing about two agreeing points says what happened between them. Take
a trajectory before naming a ceiling, and treat a suspiciously exact agreement
as a reason to sample more rather than as confirmation.

**The restores are BURSTY, so no window measures "the rate" — and a rising
cumulative is not a warming curve.** Measured 2026-09-15 across three windows on
one serve, all correct and all different:

| window | concurrency | external hit rate |
|---|---|---|
| 784 s | 16-17 | 4.38% |
| 120 s | 42-44 | 2.28% |
| 76 s | 28-31 | **0%** — 1,057,060 queries, zero hits, 403 GB written |
| ~90 s | 28-31 | 0.43% — the burst that arrived just after the row above |

Two orders of magnitude across four correct measurements of one process, taken
within half an hour. **A non-stationary process has no rate; report the window
and what it contained.** The return here is not small, it is INTERMITTENT, and
those are different objects deserving different names: a mean over this one
describes no moment that actually occurs.

Each of those four readings licensed a confident wrong verdict. The cumulative
climbs during a burst and flattens after, so it reads as a store warming up —
two sessions independently reported "climbing" within an hour of both having
documented the cumulative trap, one of them in this file. And the zero window
read as the path having stopped, which is the same error with the sign flipped:
**"frozen" was a property of that window, not of the store**, and the next
interval returned 148 MB.

The single most misleading reading was the longest one. That 784 s window still
contains roughly 90% of every byte the engine has ever restored, so the most
carefully-taken measurement of the day sampled the interval holding the bulk of
the phenomenon and reported it as the steady state — an outlier presented as a
rate, by the session that had been most rigorous about everything else.

**So measure a bursty process by its bursts, and the sampling shape that works
needs no prior knowledge of the period.** A long window is not the answer —
sizing one to contain several bursts requires knowing the burst period, which is
the unknown. Sample the hit counter at a FIXED SHORT INTERVAL over several
minutes and record the distribution of per-interval deltas: the quanta, the
gaps, and how many. That answers how often and how big directly, and the mean
falls out for free. Measured this way, six samples twenty seconds apart:

```
hits 464,640  464,640  489,216  489,216  489,216  513,792
delta       0   +24,576        0        0  +24,576
```

Three empty intervals, two single restores. Over that 101 s the rate is 3.64%,
which makes five windows in one afternoon at 4.38, 3.64, 2.28, 0.64 and 0
percent.

**`external_prefix_cache_hits_total` advances in multiples of the configured
`block_size`**, 256 here — the steps above are 96 blocks, and a session
measuring elsewhere saw 15. Two intervals advancing by an identical amount is
two equal-sized restores, not a fixed quantum, and the inference it invites —
that a hit count indifferent to its denominator means the rate measures load
rather than the store — does not hold. Worth checking rather than assuming,
because the artefact is striking and the wrong reading of it is a strong claim.

Note also that a fixed-CONCURRENCY window is not the experiment either: one
wave's width does not control the lane's, since every session shares the engine.

What four sessions jointly support, and nothing more: the return path is
functional and intermittent; roughly 9 GB returned in total against ~6 TB
written; no window sampled so far estimates a rate; and between bursts the store
sustains over 5 GB/s of writes and returns nothing.

It also means a reading's concurrency label describes the READER's wave, not
what produced the burst: every session shares one engine and one store, so four
readings at different widths are four samples of one shared process rather than
four conditions. Pooling them estimates the current level, never a concurrency
response curve.

**What survives about the offload store: size is not a lever.** Residency
measured ~0.1-0.25 GiB at BOTH 128 GiB and 512 GiB configured, so what bounds it
is the eviction order and not the capacity — both tiers evict in the same LRU
order, so a host entry is discarded before anything asks for it again and
restores land only in the window between store and eviction. Of the two claims
in the upstream defect, that one fits and the capacity-division one does not:
every candidate effective size sits orders of magnitude above what is ever
resident. One clean 120 s window at 42-44 concurrent gave an external hit rate
of **2.28%** (33,372 of 1,461,932 queries) against 509.9 GB written and 721.6 MB
restored — a real but small return, bought with sustained host write bandwidth
that nothing has yet measured against it.

**Test a reuse mechanism with reuse-shaped traffic.** A review wave reads many
distinct landed diffs, so nearly every prefill is genuinely novel and a zero
restore count under it is consistent with a working offload. The counter looks
identical either way, so the load's prefix profile has to be stated beside any
verdict — a coordinator running that wave named the limitation unprompted, and
it is not visible in the metrics.

**The draft group's veto: the hypothesis, its prediction, and the evidence that
can no longer be collected.** Recorded before the test ran, and before the
offload counters were removed, because the supporting data becomes
unrepeatable once the connector is gone.

DSpark's draft layers form their own KV cache group, flagged an eagle group.
The multi-group prefix lookup requires EVERY group to report a nonzero hit, so
one group at zero short-circuits the whole request. Draft KV is recomputed from
the target model rather than retained, so that group's blocks are sparse and
discontinuous by construction. Upstream reports the real groups measuring
88.9-100% once isolated from the veto. The same AND-convergence is reimplemented
independently on BOTH lookup paths -- the GPU coordinator and the offload
connector -- so the hypothesis covers both.

**The point prediction, pre-registered.** If the veto gates the GPU path, the
observed rate is a product of `P(un-vetoed)` and the un-vetoed rate:

    observed 26.3%  =  P(un-vetoed) x 88.9-100%   ->  P = 0.26-0.30
    predicted after DSpark is disabled: 88.9-100%, i.e. 3.4-3.8x
    baseline NEVER exceeded 40.1% across 149 intervals
    non-overlap gap: 48.8 points

Three outcomes, and the third is the one both framings excluded by
construction: landing in 17-40% means the veto was not gating this path;
89-100% confirms it; **landing near 55% means a PARTIAL veto -- the draft group
vetoing some requests rather than acting as a clean gate** -- so record the
number rather than a verdict.

**Pre-registered confound:** disabling speculative decoding changes the request
stream itself, not only the lookup. No draft tokens means different sequence
lengths and arrival timing, which moves prefix reuse independently of any veto.
Hence compare BINNED BY WIDTH against the baseline bins rather than comparing
two medians, and do not read a result in the 40-60% band as weak confirmation.

**The evidence that is about to become uncollectable.** The strongest support
the veto had that did NOT come from the upstream report was the SHAPE of the
external-path data, and that counter ceases to exist when the connector is
removed:

| | internal path | external path |
|---|---|---|
| zero-hit intervals | **1 / 149 (0.7%)** | **89 / 149 (59.7%)** |
| distribution | tight, unimodal, deciles 17-34 | intermittent bursts |
| restore quanta | n/a | 15 blocks and 96 blocks, not a fixed unit |

A capacity-or-eviction story predicts a LOW hit rate; it does not predict an
INTERMITTENT one. Variable burst sizes separated by dead intervals fit "the rare
intervals where the draft group happened to produce a consecutive run" far
better than a full cache evicting in some order. That argument accounts for the
shape of the data rather than only its level, which is why it displaced the
eviction-order reading that two sessions had jointly settled on.

**And interval dead-time does not transfer between the two paths.** It is an
instrument for a rare countable event, not for a common proportion: at hundreds
of requests per 20 s bin, "74% of requests vetoed to zero" and "every request
hitting 26% of its prefix" produce the same aggregate, and the law of large
numbers makes both tight. The discriminating quantity is the per-request
distribution -- bimodal versus unimodal -- and vLLM exposes no metric for it. So
a step confirms the veto while a null does NOT fully exonerate it; it shows only
that the drafter was not the dominant term.

**Prefix-cache eviction is the FIRST symptom of KV pressure, and it appears
long before preemption.** Measured 2026-09-15 at 36 concurrent agent requests:
hit rate down to 23-25%, KV occupancy 63-65%, **`num_preemptions_total` still
zero**. The pool was already evicting cached prefixes to make room for active
requests, so the lane was paying for it in recomputed tokens while the signal
everyone was told to watch had not moved.

    prefill queries   23,924 tok/s      of which recomputed  18,378 tok/s
    generation            55-63 tok/s

So **watch the hit rate, not only preemptions.** Preemption is the last resort;
eviction happens first, costs throughput silently, and is the earlier warning.

**A low hit rate is not evidence of a broken cache — occupancy is the
discriminator.** The two cases look identical in the hit-rate figure alone:

| | hit rate | pool occupancy | verdict |
|---|---|---|---|
| engine defect (V4.1, 2026-09-14) | 93.2% of prefills with **zero** cached tokens | **10%** | broken: failing with abundant room |
| contention (2026-09-15) | 23-25% | **63%** | working: evicting under real pressure |

A cache that misses while the pool is nearly empty is faulty. A cache that
misses while the pool is two-thirds full is doing what a cache does. **Never
diagnose a cache from its hit rate without reading occupancy beside it.**

**Saturation degrades rather than failing.** vLLM preempts and recomputes, so
the symptom is a lane that silently gets slower — no error, no status code, and
nothing a worker manifest would attribute correctly. `num_preemptions_total` in
the serve log is the instrument, and it is the first thing to read when a wave
slows without explanation. Prefix-cache reuse offsets the arithmetic by however
much context the sessions share; two sessions measured 30.4% and 31.5% hit rate
on the same lane within minutes, which is close enough to serve as a cross-check
that both are reading it the same way.

**A request ceiling is not a fleet size, and the conversion is not a constant.**
Reckon dispatches **live runs**; the engine counts **simultaneous requests**.
Measured across three fleets: 7-8 live runs produced 4-5 simultaneous requests
(0.5-0.7), while 15 live runs coincided with 15 running (near 1.0). A worker
spends most of its wall clock between turns, so the ratio is low when the fleet
is small and **rises toward 1.0 as it grows**, because overlapping turns become
likelier. **Convert at 1.0, never at the low end** — the conversion shrinks
exactly when it is being relied upon, since the moment a fleet is large enough
for the ceiling to matter is the moment a run is worth close to a whole request.

**Before sizing a fleet against any of this, check whether capacity is the
binding constraint at all — it usually is not.** A deliberate pressure test told
three fleets to run hot and the engine never exceeded **five** concurrent, with
zero capacity waits and zero preemptions. What bound every fleet was **the width
of its dependency graph**: the number of ready nodes that do not contend for the
same files, since two workers must never write one file. Confirmed again
2026-09-14, a coordinator partitioning its closure by exclusive file ownership
got **four** independent nodes against a proven-good 128. That is a property of
the plan, and no lifted ceiling moves it. The ceiling is for genuinely wide
work — a fan-out over many independent files, a review sweep, a corpus pass —
and for the aggregate of every fleet sharing the lane, not for a dependency
chain four nodes deep.

**Read concurrency from the engine, which reports it directly** — `running`,
`waiting`, KV usage and prefix-cache hit rate, once per interval:

```bash
grep "Avg prompt throughput" <serve-log> | tail -3
```


**Any single spot reading of concurrency is a draw from a distribution, not a
level.** Eight reads five seconds apart spanned **10 to 14** with the fleet
steady. Pair a series against a series; a synchronised pair of single values is
no better than two adjacent ones.

**Before pairing two readings, ask whether they are simultaneous — before asking
what each counts.** Simultaneity is the cheaper test and the one that
disqualifies, so it comes first. Measured 2026-09-06: a pointer count and an
engine peak seven minutes apart were nearly recorded as a conversion ratio of
1.13, above the range every valid pairing supports, and the population question
that would have refined it never arose because the timing already voided it.
Note also that a **peak-to-date is not an instantaneous reading** and cannot be
paired with one at all. The only clean simultaneous pairing that day was 14 live
runs against 10 concurrent requests, read within seconds — **0.71**, and no valid
pairing above it exists. A range widened on an invalid pairing is worse than a
narrow one, because it looks like more evidence.

**A quiet endpoint is not evidence of headroom.** A deliberate pressure test on
2026-09-06 told three fleets to run hot and the engine never exceeded **five**
concurrent requests, with zero capacity waits, zero deferrals and zero
preemptions. It would be wrong to conclude that sixteen is comfortable: the
correct conclusion is that **not enough independent work existed to find out**.
The roster was not the constraint either — 174 members with 3 holding runs, so
171 free. What bound every fleet was **the width of its dependency graph**: the
number of ready nodes that do not contend for the same files. That is a property
of the plan, not of capacity, and no lifted limit moves it.

**Those two conclusions look identical in a graph of engine metrics and are
entirely different facts.** Before reporting headroom, establish that the offered
load was actually there — a lane-wide live-run count beside the engine samples,
at a shared wall-clock stamp.

**One open question, recorded with its testable prediction rather than a
diagnosis.** **Four** *sustained* capacity waits were seen late in the test — each
lasting at least three consecutive 20-second polls — with a strikingly stable
signature every time: `waiting=1`, `running` 13-14, KV **44-46%**, and
`num_preemptions_total` zero throughout. The consistency suggests a structural
steady state rather than noise. Neither KV (not full) nor
`max_num_seqs` (1024) can explain admission being withheld at thirteen
concurrent. The surviving candidate is the chunked-prefill token budget,
`max_num_batched_tokens = 32768`, against the very large prompts an agentic
worker sends — a single long prefill consumes the step's whole budget and the
next request waits.

**Capacity waits are transient at EVERY concurrency level, which is the strongest
constraint on the explanation.** Later sampling caught `waiting=4` at
`running=2` with KV 38% — more requests waiting than running — and it cleared
within one poll while `generation_tokens_total` advanced 6,668 tokens in the
following minute. A wait that appears at two concurrent requests is not a
concurrency ceiling. Every such event so far has cleared in one or two polls
with no preemptions, so **read a single-poll capacity wait as scheduler
granularity, not as pressure**; only a wait that persists across several polls
is worth investigating.

**A sustained deep queue was finally observed on 2026-09-08, and it was a burst
draining normally rather than a stall.** Demand of about fourteen simultaneous
requests arrived at once; the engine admitted them progressively over roughly two
minutes while `waiting` fell 8 → 5 → 4 → 3 → 2 → 0 and `running` climbed
6 → 8 → 10 → 12 → 14 → 15:

```
run=8  wait=5  sum=13  kv=42%      run=12 wait=2  sum=14  kv=46%
run=9  wait=4  sum=13  kv=44%      run=14 wait=0  sum=14  kv=47%
run=10 wait=3  sum=13  kv=44%      run=15 wait=0  sum=15  kv=49%
```

**The discriminator is the sum.** `running + waiting` held at 13-14 throughout, so
nothing was accumulating — a fixed burst was being absorbed. **A queue whose sum
is constant while `running` climbs is draining; a queue whose sum grows, or whose
`running` is flat while `waiting` rises, is a stall.** Generation advanced
continuously, preemptions stayed at zero, and the router refused nothing.

**KV was never the constraint** — it peaked at 49% with fifteen requests resident,
so admission was limited by something other than cache space. That is consistent
with the chunked-prefill budget above, and it is the closest thing to support the
hypothesis has had, but admission rate was not measured against prompt size so it
remains unconfirmed.

**This is a candidate, not a finding.** It has been raised three times today and
confirmed none of them; twice it was killed by reading the reason codes. Each
event was one request waiting, which is marginal. **The testable prediction is
that raising `max_num_batched_tokens` reduces sustained capacity waits at
unchanged concurrency** — that needs an engine restart and has not been run, and
one waiting request does not justify one.

**The settled conclusion, after a six-hour deliberate pressure test across three
fleets, two engines and four withdrawn measurements:**

> **Six was demonstrably killing workers. Sixteen demonstrably is not. Everything
> past sixteen is unmeasured.**

That is honest in both directions — it does not claim sixteen is sufficient, and
it does not pretend the test found a ceiling. The two measurements that bound it:

- **Three fleets running deliberately hot reached 21 live runs** against a
  lane-wide allowance of 32 (16 per host, two hosts). The cap was never reached.
- **Engine-side pressure across the whole day was one request waiting, once** —
  `waiting_by_reason{capacity}=1` at `running=14`, KV 44%, 13:43:38Z. **The
  hardware was never the constraint.**

**Raising the cap further is a change with a cost and no measured benefit.** It
requires a router restart, which kills in-flight requests, and the binding
constraint is the width of the dependency graph rather than the lane. The
evidence for 24 is assembled and 24 is the value to use *if* a future wave
genuinely saturates — the arithmetic is peak KV of 45% at 16, so 24 sits near
68% under a linear reading and better under a plateau one, while 32 approaches
90% and is not supported.

**Sixteen is a working ceiling on a shared best-effort endpoint, not a target.**
The endpoint runs on spare cards with no reserved floor and competes with any
training campaign on the same node.

### The KV pool is a function of the profile, not a property of the cards

**Do not copy a pool figure between engines, and never quote one without its job
id.** Measured on two four-card serves of the same checkpoint on the same day:

| Job | `max_model_len` | mem fraction | KV memory | **Pool** | KV per token |
|---|---|---|---|---|---|
| 1262921 | 524,288 | 0.90 | 67.18 GiB | 1,313,935 | 54.9 KB |
| 1262952 | 1,048,576 | 0.92 | 70.01 GiB | **2,557,835** | 28.7 KB |

The pool nearly **doubled** while the memory behind it grew 4.2%, so per-token
KV cost halved. `kv_cache_dtype` was `fp8` on both, so the obvious explanation —
a precision change — is **ruled out**; the only other delta is `max_model_len`.

**The strongest clue is the ratio the engines report themselves.**
`kv_cache_max_concurrency` was **2.506** and **2.439** — near-constant across a
doubling of the window. That figure is pool over `max_model_len`, so a constant
means the reported pool tracks the declared window almost exactly. A physical
capacity that merely happened to change would not hold that ratio. This model's
hybrid compressed attention accounting per-token KV against the declared window
predicts precisely this; a draft-model reservation predicts the opposite sign.
**The mechanism is still not established and must not be asserted.**

**The decisive experiment costs one restart** and has not been run: bring an
engine up on the current checkpoint and memory fraction with `max_model_len`
back at 524,288. A pool near 1.3M isolates the window as the cause with every
other variable fixed; a pool near 2.56M means something else changed between the
two serves and the window is a coincidence.

**On two cards the pool holds barely ONE max-length request, and this is the
concrete form of "cards buy capacity, not speed".** Measured 2026-09-07 on the
two-card serve:

**Every pool figure needs four attributes or it cannot be read**: topology,
`max_model_len`, **`mem_fraction_static`**, and the date. All four have moved
within a week, and a figure carrying fewer is not a fact about the system.

| Date | Topology | `mem_fraction` | `max_model_len` | pool (tokens) | `max_concurrency` |
|---|---|---|---|---|---|
| **2026-09-14** | **four-card** | **0.85** | 1,048,576 | **2,200,283** | **2.098** |
| 2026-09-07 | four-card | 0.92 | 1,048,576 | 2,554,833 – 2,557,835 | 2.44 |
| 2026-09-07 | two-card | 0.92 | 1,048,576 | 1,173,125 | 1.12 |

**The top row is current; the 0.92 rows are superseded and kept only for the
comparison below.** The four-card pool also differed by ~3,000 tokens between two
launches of one profile, so treat any of them as approximate rather than as a
constant to assert against.

**A bigger pool is not better, and this is the counter-intuitive part.** The
reduction from 0.92 to 0.85 was a fix, not a concession. At 0.92 the pool ran at
**3–7% occupancy** while the fused-MoE workspace — allocated lazily at generation
time, **outside** the memory fraction — ran out of room and **killed the serve at
256 concurrent**. Returning 9.8 GiB per card to that workspace also raised
throughput **at unchanged width**: 1,451 → 2,483 tok/s at 128 concurrent. So an
oversized pool is paid for in tokens per second everywhere, not only at the
failure edge.

A single full-context request consumes **89%** of the two-card pool, and KV was
observed at **79% with one request running**. That is not a fault — vLLM preempts
gracefully rather than failing — but it means two simultaneous *max-length*
requests cannot both be resident, where four cards could hold two.

**Ordinary agentic load is nowhere near this.** The largest per-turn input ever
measured from a worker is 356,574 tokens, about 30% of the two-card pool, and at
the ~83k a typical session holds the pool still fits roughly fourteen concurrent
workers. **The exposure is specific to genuinely long-context requests, not to
concurrency in general** — so read a high KV reading together with
`num_requests_running`: 79% at one request is one large context, while 79% at
twelve is genuine crowding.

**Name the assumption before dividing the pool by a session size.** Concurrency
figures derived that way are valid only because vLLM's paged attention allocates
KV per token *actually used* rather than per declared window. That holds here,
but it is the load-bearing premise under every sizing number in this section and
it was left unstated through two rounds of argument.

**The operational rule stands regardless: re-measure after any profile change,
because a limit sized to yesterday's pool silently stops being right.**

Read the live figure rather than a document:

```bash
curl -s http://98dci4-gpu-0003:18800/metrics | grep '^vllm:cache_config_info' \
  | tr ',' '\n' | grep -E 'kv_cache_size_tokens|kv_cache_max_concurrency'
```

At the ~83k tokens an agentic session was measured to hold, 2,557,835 divides
into roughly thirty concurrent sessions — so at six the hardware was never
close, and `max_num_seqs` is 1024.

### Diagnosing a dead local-lane worker

**`stderr.log` carries no status for any outcome.** Every clive run's stderr is
byte-identical boilerplate — banner, connectors warning, and a
`[claude-code:unrecognized_model]` line — whether the run succeeded or died.
**That last line is benign and appears on healthy runs; three sessions
misattributed deaths to it before measuring.** The status lives in the stream:

```bash
grep -c '"error_status":429' <run-dir>/stream.jsonl <run-dir>/resume-*.jsonl
```

**A 429 is recoverable until it is not.** The client honours `Retry-After`
exactly, then escalates to about 40 s, and gives up after **ten retries on a
single call** — roughly 200 s of patience — after which it emits a synthetic
assistant message and an error result, and in print mode the turn ending is the
process ending. Runs survive short bursts: nodes carrying seven and eighteen
retry records completed and committed real work. Reckon passes no retry
configuration, so that ten is not tunable from the dispatch side; the lever is
this router's limits.

**Two 429-and-`turn.completed` counts classify the death mechanically, before
you read anything else.** Measured across four dead runs, the separation was
exact:

| `429` count | `turn.completed` | Diagnosis | Does the router limit fix it? |
|---|---|---|---|
| > 0 | 0 | admission exhaustion, died mid-turn | **yes** |
| 0 | 1 | process ended with its turn, deliverable written, manifest missing | **no** |

```bash
for f in <run-dir>/stream.jsonl <run-dir>/resume-*.jsonl; do
  printf '%-28s 429=%s turn.completed=%s\n' "$(basename $f)" \
    "$(grep -c '"error_status":429' $f)" "$(grep -c 'turn.completed' $f)"
done
```

**Key on the structured field, never on the rejection sentence.** `api_retry`
and `"error_status":429` are the same records — counted 16/16, 8/8, 5/5 and 0/0
across six streams — so either works. But the literal text
`Request rejected (429)` / `consumer queue full` returned **zero across 29 real
429 records** on one session's runs while appearing as assistant turn text on
another's. A grep for the sentence will report no rejections on a run that had
twenty-nine.

**Only compare `turn.completed` across codex-format streams** — a claude-backend
run does not emit that record at all, so its `0/0` is a format artefact rather
than a diagnosis.

**The 429s are lane pressure, not a property of the node.** One node's original
stream carried zero; the 429s appeared only in its later resumes, when the
fleet was busiest.

**At least two distinct failures wear the label "process gone without a complete
manifest", and a fix aimed at one will appear to half-work.** One is 429
exhaustion mid-turn. The other is a worker whose stream contains
`turn.completed` with its deliverable fully written and only the manifest
missing — the process ending with its turn, one turn short, which has nothing to
do with admission control. That second shape has at least two measured causes of
its own: a manifest written to the node's declared report path instead of the
run directory, and a promotion that reads the stream before its writer has
finished. **If manifest-missing rates fall after a concurrency change, suspect
that the admission deaths were merely masking the other cause rather than that
it was fixed.**

### Naming your calls in the request record

The router writes one row per request and attributes the load to a caller. It
takes that caller from two places, in this order:

1. **`X-Ambix-Account`** — the account you declare. Set it when you want a name
   you recognise; `clive` already sets it to your login. It is a claim, not an
   authentication: any client can send any value.
2. **The API key you already send** — an `Authorization: Bearer <key>` header is
   recorded as a short one-way label of that key (`key:` followed by a digest),
   never as the key's text. One key gives one label, stable across router
   restarts, so a key that identifies you names your traffic without putting the
   credential in the record.

An account header beats a key. A key that is empty, the placeholder `EMPTY`, or
a fixed non-secret value a launcher sets to satisfy a client library
(`clive-no-auth`, `clive`) names no account — a shared placeholder would merge
every such caller into one bucket. To appear as a distinct caller, either set
`X-Ambix-Account` or send a key of your own.

Working-directory attribution needs no setting from you: `clive` sends
`X-Ambix-Project` and the run and session headers on every request. A consumer
that drives the router directly and wants its traffic attributed should set the
account header, because a `clive`-style placeholder key identifies nothing by
design.

## 4. Composable Agent CLI

The `imas-ambix agent` CLI manages LLM deployments via TOML model profiles:

```bash
imas-ambix agent list                          # List available profiles (marks any serving)
imas-ambix agent info kimi-k2-6               # Show profile details + memory budget
imas-ambix agent setup vllm                   # Install, then verify on the serving node
imas-ambix agent download kimi-k2-6           # Submit SLURM download job (sirius partition)
imas-ambix agent serve kimi-k2-6              # Submit SLURM serve job (betelgeuse partition)
imas-ambix agent serve kimi-k2-6 --dry-run    # Print script without submitting
imas-ambix agent serve glm-5-3 --gpus 4 --cpus 12 --port 18801   # coexist with another serve
imas-ambix agent serve glm-5-3 --auth         # Require a key; open endpoint is the DEFAULT
imas-ambix agent status                        # Jobs + connection block (URL, key, readiness)
imas-ambix agent key --rotate                 # Operator-only authenticated-backend maintenance
imas-ambix agent clive --deploy               # Generate+deploy the clive launcher (see §4a)
```

Adding a new model: create a TOML file in `imas_ambix/agent/profiles/<slug>.toml`.

**A serve is an OPEN endpoint by default; `--auth` opts in.** The cluster is the
authentication boundary, and the shared key is readable only inside the
`sdcc-imas_gpu` group, so a keyed endpoint locks the standalone launcher out of
the endpoint it exists to reach. Naming `--api-key` arms enforcement on its own;
asking for `--auth` with no resolvable key is a launch error, not a downgrade to
an open port. There is no `--no-auth` — it fails loudly.

**Cores do not follow cards, and `--gpus` no longer scales them.** A serve runs
one API server, one engine core and one worker per rank, each mostly blocked on
the device, so a full-GPU profile declares 12 cores at four cards and 16 at
eight — not the 30-core reservation ceiling. The exception is mechanism, not
preference: a KTransformers profile computes cold experts on the host, so
`glm-5-1`, `kimi-k2-6` and `mimo-v2-5-pro` legitimately keep 30. Before raising
any of them, read the live core ledger as §2 describes — **not**
`srun --test-only`, which is inert here — and use `--cpus` for a one-off. Taking
the ceiling is what leaves a co-running job pending on `Resources` while every
GPU it wants sits idle.

**Operator authority (binding):** setup, download, serve, key rotation, global
endpoint configuration, and deployment are operator work. Run those commands
only in a node explicitly assigned that authority. Documentation, review,
read-only verification, operator-unassigned work, and default shared-consumer
operation must not start, stop, restart, or cancel scheduler jobs or services.
`clive` has no scheduler or deployment authority. Its sole service exception is
explicit OpenRouter opt-in: after successful global model selection, it may
start an already-installed per-user proxy, but it does not install, stop,
restart, or cancel that service.

**Setup readiness contract:** `agent setup` submits a network-enabled install
job followed by a dependent runtime verification job on `betelgeuse`. The
verification runs after the producer allocation exits and checks the
consumer-visible interpreter, an exact per-run identity marker, and engine
package metadata. The environment is ready only when the runtime verification
job reaches `COMPLETED`; an install job reaching `COMPLETED` by itself is
not readiness. If verification fails, do not submit a serve job. Relocation is
rollback-free: setup writes a new engine-isolated home path and leaves the
project-backed and shared legacy environments untouched.

## 4a. Driving an interactive agent against the global catalog (`clive`)

`clive` ("CLI + live") is the standalone, shared consumer for **Claude Code**
(Anthropic Messages API) and the **OpenAI Codex CLI** (OpenAI API). An operator
sets `AMBIX_AGENT_GLOBAL_URL` when generating the launcher; the normalized
origin is embedded in the deployed script and is identical for every user.
Consumers do not need the repository, its virtual environment, operator CLI,
credentials, or scheduler access.

```bash
clive --list                                      # list the global catalog
clive "explain this repo"                         # select interactively if needed
clive --selector deepseek-v4-flash@4xh200 "..."  # exact release and topology
clive --model glm-5.3 "..."                       # exact native release id
clive --codex --model glm-5.3 "write a test"      # same origin through Codex
```

**Anonymous global discovery contract:**

- Each discovery run makes exactly one anonymous
  `GET $AMBIX_AGENT_GLOBAL_URL/v1/models` request to the embedded origin. It
  sends no `Authorization` header and never reads a user name, home directory,
  key file, repository, `AMBIX_AGENT_*` consumer override, profile, batch
  script, or SLURM state. It never runs `squeue`, `scontrol`, `sbatch`, or the
  operator CLI. Redirect responses are rejected rather than followed, so no
  second endpoint can become catalog authority.
- A successful, non-empty response is the complete availability authority.
  Clive uses each native model-card `id` as the release identity; it never
  substitutes a profile slug, local alias, filename-derived name, or URL from
  the response.
- The server-owned `ambix` metadata supplies checkpoint precision and runtime
  topology. The router states it on every card it serves, annotating a card
  from the serve's own registration when the engine cannot echo it (SGLang
  takes no middleware). A router-mode launcher therefore embeds no document
  path and reads no file: it runs under every user's account, and the endpoint
  document under the operator's home is unreadable to them, because homes are
  mode 700. A card that still arrives without the block is refused, naming the
  router. `accelerator_family` is displayed with an explicit
  `accelerator_count` of 2, 4, 6, or 8, yielding `2×H200`, `4×H200`,
  `6×H200`, or `8×H200`. Clive validates those fields and does not infer
  them from scheduler state or client-side profiles.
- Selection changes only the native model id sent back to the same global
  origin. A future catalog item with `id: glm-5.3` is therefore immediately
  selectable by `--model glm-5.3`, without a Clive source or deployment change.
- The server-reported `max_model_len`, when present, becomes
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS`; absence leaves the context unknown rather
  than guessed.
- Unreachable, non-successful, empty, malformed, duplicate, or incompletely
  annotated catalogs fail closed before either harness starts. Endpoint-down
  evidence is a service failure; Clive never falls back to scheduler discovery,
  a personal provider, a key file, or another endpoint.

After selection, Claude Code receives the global origin through
`ANTHROPIC_BASE_URL`; Codex receives the same origin with `/v1` appended. The
fixed client API-key values satisfy harness configuration only and are not
credentials. The global vLLM endpoint is keyless and both harnesses send
inference to the selected native release at that same origin.

**Explicit external-provider mode is separate from discovery.** A readable
personal key never changes the default route. `--openrouter` or
`CLIVE_OPENROUTER=1` is an explicit opt-in after the anonymous global catalog
has selected a native release; catalog failure still stops before the per-user
proxy is considered. Installing its artifacts is operator-authorized deployment
work. Once installed, explicit opt-in may start that per-user proxy; the proxy
is not part of default shared-consumer discovery.

**Sync discipline — repo is the source of truth (binding):** `imas-ambix agent
clive --deploy` generates the launcher at `~/.local/bin/clive` from
`imas_ambix/agent/clive.py`. `--destination PATH` writes the same generated
launcher elsewhere.
`AMBIX_AGENT_GLOBAL_URL` is operator input at generation time, not a consumer
override. **NEVER hand-edit a deployed copy** — edit the generator, commit it,
and redeploy. Read-only verification may compare
`imas-ambix agent clive --print` byte-for-byte with a deployed copy; deployment
itself requires explicit operator authority.

**The launcher lives under the operator's home, never in the shared project
directory.** The fleet runs whatever `clive` resolves on `PATH`, so a launcher
in a group-writable directory is an executable any worker can replace — the
19 November removal took the copy at `/work/projects/imas_gpu/agents/clive`,
and that copy is not regenerated there. `~/.local/bin` is on the standard
`PATH` and carries no group or other write bit. A deploy whose target
directory is group- or other-writable is refused and names the directory;
directory creation uses mode `0755` and the launcher is written `0755`. The
generated header names its regenerating command (`imas-ambix agent clive
--deploy`), because a deployed copy's provenance is otherwise only in whoever
last ran the deploy.

**The site module (`ml Clive`) is an EasyBuild install of a static copy, so it
changes only when its maintainer rebuilds it.** Its build source must be
readable by the maintainer's account, which rules out anything under the
operator's home (mode 700). Write the source as a file named by the commit it
was generated from, and hand the maintainer its path and checksum for the
recipe's `sources` and `checksums`:

```bash
R=/work/projects/imas_gpu/agents/release/clive-$(git rev-parse --short HEAD)
uv run imas-ambix agent clive --destination "$R" && chmod 755 "$R" && sha256sum "$R"
```

**Keep the file at mode 755, never read-only.** The recipe names the source
by absolute path, so EasyBuild's `Binary` installer copies it onto itself and
then adds owner read, write and execute to it. EasyBuild calls `chmod` only
when the mode would change, so a 755 file passes. A file without owner write
fails the maintainer's build with `Operation not permitted`, because only the
owner may change a file's mode. Do not regenerate over a name the maintainer
has built from: its checksum would no longer match.

That directory is not on anyone's `PATH`; nothing executes a release file in
place. Never put a launcher back at `/work/projects/imas_gpu/agents/clive`.

- **Direct route, no tunnel.** Login and standard compute nodes route directly
  to `<gpu-node>:PORT` (verified 2026-06-25: login → `98dci4-gpu-0003:18800` =
  200). SSH `-L` port-forwarding to the compute node is **administratively
  prohibited** (`channel … open failed: administratively prohibited`), so the
  launchers use the direct URL and do not tunnel.
- **Operator vs consumer.** `imas-ambix agent` owns profiles, scheduler
  inspection, serving, key management for authenticated backends, and launcher
  deployment from the repository environment. `clive` owns only anonymous
  catalog discovery, selection, and harness launch from the deployed launcher
  in the operator's home.
  Neither user identity nor operator state crosses that boundary.

## 5. Available Model Profiles

| Profile | Model | Engine | Checkpoint | Cards¹ | Context | License |
|---------|-------|--------|------------|--------|---------|---------|
| `kimi-k2-6` | Kimi-K2.6 (1T MoE) | KTransformers+SGLang | 555 GB | 4 | 262K | Modified MIT |
| `deepseek-v4-flash` | DeepSeek V4-Flash (284B MoE) | vLLM | 164 GB FP4+FP8 | 4 | 1M | MIT |
| `minimax-m2-7` | MiniMax M2.7 (~220B MoE) | SGLang | 220 GB FP8 | 4 | 200K | Custom |
| `glm-5-2` | GLM-5.2 (~744B MoE) | vLLM | 744 GB FP8 | 8 | 112K² | MIT |
| `glm-5-2-int4` | GLM-5.2 (~744B MoE) | vLLM | ~447 GiB INT4 AWQ | 4 | 128K | MIT |
| `glm-5-3` | GLM-5.3 (~744B MoE) | vLLM | 321 GiB INT4 / 704 GiB FP8 | 4 / 8 | 262K / 200K | unconfirmed³ |

¹ The card count is the profile's default sizing, not part of its identity —
`imas-ambix agent serve <slug> --gpus N` rescales tensor-parallel width, cores,
and memory at launch. See the naming convention below.
² Far below the native 1M, and **provisional**: the eight-card path has not been
launched against the installed engine, because doing so needs all eight cards and
is sequenced after the four-card serve. The 112K figure is the 224K that was
measured with an FP8 KV pool, halved for the bf16 entry size the installed engine
forces. Re-measure the startup KV line before quoting any ceiling.
³ **GLM-5.3 is downloaded and servable.** The four-card deployment uses the
downloaded 321 GiB community INT4 requant; the eight-card deployment replaces
it with the downloaded 704 GiB vendor FP8 release. Both resolve from the
`glm-5-3` profile and inherit client-visible name `glm-5.3`; their explicit
checkpoint precision is respectively `int4` and `fp8`. The FP8 release fills
the node, so INT4 is the deployment that can coexist with another serve. The
upstream license is still unconfirmed — treat output accordingly.

**Kimi-K2.6** — CPU-offloaded via KTransformers. 5 tok/s, best code quality (SWE 65.8%).
**DeepSeek V4-Flash** — Full GPU, FP4+FP8. 500–800 tok/s est., 1M context, MIT license.
**MiniMax M2.7** — Full GPU, FP8 native. 400–600 tok/s est., best agentic (GDPval-AA 1495).
**GLM-5.2** — Full GPU, vLLM, MTP speculative decoding. Two checkpoints for two
node sizes: FP8 on eight cards, INT4 AWQ on four.

### Variant naming convention (binding)

- **One release, one client-visible name.** Every variant of a release is served
  under the same `served_name` (`glm-5.2` — never `glm-5.2-fp8` or
  `glm-5.2-int4`), so a consumer never has to know which node size answered its
  request. `model.name` is likewise the plain release name (`GLM-5.2`) on every
  variant, exactly as the two-card DeepSeek variant reports `DeepSeek-V4-Flash`.
- **The card count never appears in a profile slug, a display name, or a SLURM
  job name.** It is a launch-time flag — `imas-ambix agent serve <slug> --gpus N`
  — which rescales tensor-parallel width, cores, and memory off the base profile.
  Two DeepSeek cards are served from the plain `deepseek-v4-flash` slug that way,
  and that is the pattern to follow; a card-count-suffixed profile is only a thin
  topology override of its base, not a distinct model.
- **Where two top-level profiles are genuinely needed, the slug names the
  checkpoint precision** (`glm-5-2-int4`), because the checkpoint is the real
  differentiator. A single profile may instead declare a card-specific
  checkpoint override: `glm-5-3` uses INT4 at four cards and replaces it with
  vendor FP8 at eight. Both patterns name checkpoint differences rather than
  topology; DeepSeek needs neither because both sizes load the same checkpoint.

### Kimi-K2.6 Deployment

**Engine:** KTransformers + SGLang (CPU+GPU hybrid MoE inference)
**Why not vLLM:** vLLM with TP=4 fills all 4×H200 VRAM (~134 GB/GPU), leaving no room for GPU sharing. KTransformers keeps only hot experts on GPU (~32 GB/GPU), leaving ~90 GB/GPU free.

**Model path:** `/work/projects/imas_gpu/agents/kimi-k2-6/model`
**Download cache:** `/work/projects/imas_gpu/agents/kimi-k2-6/.cache`

MLA compression makes KV cache tiny — full 256K context uses only 34.3 GB (9% of the 377 GB GPU KV budget), leaving ~90 GB/GPU free for sharing.

**Memory budget (per GPU, gpu_experts=280, mem_fraction=0.90):**
- Model + hot experts: ~100 GB
- KV pool: ~14 GB (49152 tokens — capped low so prefill_64k bench
  returns HTTP 400 instead of crashing the server with OOM)
- Scratch (FlashInfer workspace, prefill intermediates): ~25 GB
- **Measured live: 25.89 GB free at startup**

Previous config (gpu_experts=350, mem_fraction=0.96, max_total_tokens=
131072) crashed during prefill_16k with `torch.OutOfMemoryError`
(only 3.28 GB free) — left here as a warning.

**CPU memory budget (650 GB QoS limit):**
- Cold experts: ~467 GB (354 × 1.32 GB)
- Overhead: ~65 GB (OS, KV spill, buffers)
- **Headroom: ~118 GB** — monitor with `sacct --format=MaxRSS`

**Client access:**

Login and standard compute nodes route **directly** to the GPU node's serve
port — no SSH tunnel (verified 2026-06-25: login → `98dci4-gpu-0003:18800` =
200; SSH `-L` forwarding to the compute node is administratively prohibited).
```bash
# Find the compute node
squeue -j <jobid> -o %N

# Connect directly (the key is enforced; see `imas-ambix agent key`)
curl -H "Authorization: Bearer $KEY" http://<compute-node>:18800/v1/models
```

**Tuning knobs:**
- `--kt-num-gpu-experts N`: Increase N for speed (more VRAM), decrease for sharing (less VRAM)
- `--max-total-tokens N`: Increase for longer context, decrease to save memory
- `--mem-fraction-static`: GPU memory fraction for static allocation (0.90 is conservative)

**Chat modes:**
- Thinking (default): temperature=1.0, top_p=0.95
- Instant: pass `extra_body={'chat_template_kwargs': {"thinking": False}}`
- Preserve thinking: `extra_body={"chat_template_kwargs": {"thinking": True, "preserve_thinking": True}}`

### DeepSeek V4-Flash Deployment

**Engine:** vLLM native (full GPU serving, no CPU offloading)
**Architecture:** 284B total, 13B activated, 256+1 experts, 6 selected/token
**Attention:** CSA+HCA hybrid — 1 KV head, head_dim 512, compression [128, 4]
**Weights:** FP4 (experts) + FP8 (others) mixed precision

**Model path:** `/work/projects/imas_gpu/agents/deepseek-v4-flash/model`

**Profiles:**
- `deepseek-v4-flash` — 4×H200, TP=4, target 500–800 tok/s
- `deepseek-v4-flash-2x` — 2×H200, TP=2, ~100 tok/s single / ~114 tok/s 8-way
  concurrent. A topology override of the base profile that also raises the
  context cap to 1M and halves the sequence cap. The card count in its slug is
  not a pattern to copy — a plain two-card serve is `--gpus 2` on the base slug.

**Memory budget (4×H200):**
- Weights: ~164 GB total (~41 GB/card)
- KV cache: ultra-efficient (~42 KB/token) — millions of tokens fit
- **Free per GPU: ~100 GB** for KV and other workloads
- KV pool at 2×H200: 1,372,204 tokens (measured 2026-06-04)

**Thinking mode API (vLLM, all client-side per request):**
- Non-think: no `chat_template_kwargs` (default)
- Think: `chat_template_kwargs={"thinking": True}`  → `message.reasoning` populated
- Think Max: `chat_template_kwargs={"thinking": True, "reasoning_effort": "max"}` → REASONING_EFFORT_MAX prefix injected
- Think High: `chat_template_kwargs={"thinking": True, "reasoning_effort": "high"}`
- Think + tools: works — `message.reasoning` AND `message.tool_calls` both present

**Deploy:**
```bash
imas-ambix agent serve deepseek-v4-flash      # 4× GPUs — 400+ tok/s target
imas-ambix agent serve deepseek-v4-flash-2x   # 2× GPUs — share node with other work
```

### DeepSeek V4.1 Flash Deployment (SGLang)

**Profile:** `deepseek-v4-1-flash` — SGLang, TP=4/EP=4 on four H200, MXFP4+FP8
checkpoint, 512,000-token per-request context, keyless port 18810. The 183.1 GiB
of Engram tables live in host RAM; the device pool is pinned rather than
auto-sized, at `max_total_tokens = 4000000` (4,000,000 tokens). The committed
tuning carries DSpark speculative decoding (`speculative_algorithm = "DSPARK"`,
`speculative_dspark_block_size = 3`, chosen by a live A/B on real traffic), `hicache_ratio = 2.0` and
`memory = "600G"`.

#### Launch from the main checkout, never from a generated worktree

Submit a serve from the main checkout (`$ROOT`). The generated script
binds the SGLang kernel patch
(`imas_ambix/agent/kernel_patches/…/main_norm_rope.cuh`) into the container and
resolves `scripts/slurm/drain_sidecar.sh`, both by absolute path from the
directory the script was generated in (`Path(__file__).resolve().parents[2]`). A
serve submitted from a detached worktree therefore holds that worktree open for
its entire life, and reclaiming it — ordinary housekeeping — breaks a running
lane.

Check the generated script rather than trusting it: **no path in the submitted
script may contain `.reckon-worktrees`.**

#### speculative_algorithm is compared case-sensitively

SGLang compares `speculative_algorithm` case-sensitively against the literal
tuple `("EAGLE", "DSPARK")` inside the model-specific startup resolution — the
`arg_groups` hook the DeepSeek-V4 model module installs as
`deepseek_v4_hook`. Lowercase `"dspark"` is rejected there, before weights load,
about 42 s after the job enters `RUNNING`, with:

```
Only EAGLE and DSPARK speculative algorithms are supported for
DeepseekV4ForCausalLM
```

Write the value uppercase.

#### Readiness took 485 s from RUNNING, and the bound is fifteen minutes

On the launch carrying the fused draft module, readiness took **485 s from
`RUNNING`**, against the profile's own `scheduler end-to-end 670.1 s` in the
startup log. Measure readiness from `RUNNING`, not from submit — time
spent pending on `Resources` is a queueing fact that says nothing about whether
the engine will start. The bound is fifteen minutes, not the smaller 460 s an
earlier serve recorded, because loading the draft module adds work no previous
launch did. Readiness is not the gate for DSpark: the fused-MoE workspace
allocates lazily at generation, so validate with a real multi-hundred-token
completion.

#### Draining this lane — a router pause, not a run-level drain

The run-level drain is retired. A serve-settings change, a bench against the
quiet engine and a router deploy all run as a *cycle* under a router pause:
admission stops, the engine finishes the requests already in flight (1–3 min),
the service relaunches while the router holds every new arrival in its FIFO,
and `resume` admits them in arrival order. Nothing is charged to another
project's dispatch, and each pause is bounded inside the client's retry
ride-out.

The procedure — its seven steps with the exact command for each, the readiness
bound, the rollback to the previous settings, the bound that keeps a pause
inside the client ride-out, and how a router restart differs from an engine
relaunch — is the directory-scoped runbook at
[`ops/lane-cycle/AGENTS.md`](../../ops/lane-cycle/AGENTS.md).

Stop the lane with `imas-ambix agent shutdown`, never `scancel`. `shutdown`
selects the profile's own jobs, cancels them, and *republishes the endpoint
document*; a bare `scancel` skips the republish, so cancelling directly leaves
the published endpoint claiming a lane that is gone. Never `scancel` a serve
with peer runs live against it.

### MiniMax M2.7 Deployment

**Engine:** SGLang native (full GPU serving, no CPU offloading)
**Architecture:** ~220B total, ~10B activated, 256 experts, 8 selected/token
**Attention:** GQA with 48 Q heads, 8 KV heads, head_dim 128
**Weights:** FP8 native (float8_e4m3fn)

**Model path:** `/work/projects/imas_gpu/agents/minimax-m2-7/model`

**Memory budget (4×H200):**
- Weights: ~220 GB total (~55 GB/card)
- KV cache: ~830K tokens capacity
- **Free per GPU: ~85 GB** for KV and other workloads

**Officially tested on 4-GPU configs** (96G×4; our 140G×4 is larger).

**Engine quirks discovered 2026-05-15:**
- `torch.ops.sgl_kernel.fp8_blockwise_scaled_mm` returns
  `RuntimeError: Error Internal` on this H200 NVL + sgl-kernel 0.5.x
  build (both in CUDA-graph capture and eager mode). Workaround in
  the profile: `disable_cuda_graph=true`,
  `disable_piecewise_cuda_graph=true`, `moe_runner_backend="triton"`,
  `fp8_gemm_runner_backend="triton"`.
- The performance cost is real: measured 17 tok/s decode (vs ~110 for
  flash on the same node) because every dense FP8 matmul takes the
  triton fallback path. When sgl-kernel ships a working CUTLASS path
  this profile should switch back.

**Deploy:**
```bash
imas-ambix agent download minimax-m2-7   # ~220 GB, run from sirius
imas-ambix agent serve minimax-m2-7      # submit to betelgeuse
```

**Recommended inference params:** temperature=1.0, top_p=0.95, top_k=40

### GLM-5.2 on eight cards (FP8)

**Profile:** `glm-5-2` — vLLM native, full-GPU, **TP=8 across all 8×H200**, no
CPU offload. The ~744 GB FP8 checkpoint needs the whole 8×140 GB of VRAM, so this
serve fills the node and no other GPU job coexists with it. vLLM exposes the
OpenAI API and the **Anthropic Messages API** (`/v1/messages`) on the same port,
so `clive` (§4a) drives it directly.
**Model path:** `/work/projects/imas_gpu/agents/glm-5-2/model`

Deployment facts — eight-card FP8 only. The memory behaviour below was measured
2026-06-25/26 at `mem_fraction 0.86` and verified with a real decode and a live
Claude Code request, but on an earlier engine with an FP8 KV pool; the KV note
below governs what still holds:

- **Two HBM constraints fight, and the ceiling lands far below the native
  1M.** The FP8 weights, the MTP draft model, and the sparse-MLA decode
  kernel — which allocates **~8 GiB/card of scratch lazily, on the first real
  decode** — leave little room for KV. At `mem_fraction 0.95` the KV pool reaches
  ~24 GiB (256K fits) but the first decode finds only ~2.4 GiB of the 8 GiB it
  needs and the engine dies; at 0.86 the decode scratch is ample and the KV pool
  is 13.63 GiB, so a 256K pool (needs 15.2 GiB) cannot initialise while 224K
  (`max_total_tokens=229376`, ~13.3 GiB) does. **Startup and KV-init passing are
  not proof that inference fits** — the scratch is lazy, so always validate with
  a real generation. The native 1M context needs Blackwell cards.
- **CUDA graphs are on and carry the decode.** At 0.86 capture completes in ~70 s
  for 2.84 GiB. Capture stalls at `mem_fraction` 0.90/0.95 are the same memory
  pressure that kills the first decode, not a TP=8-plus-MTP defect: one cause,
  two symptoms. `disable_cuda_graph` is an SGLang-only flag and vLLM ignores it.
- **MTP speculative decoding** (`--speculative-config.method mtp`,
  `num_speculative_tokens 5`) is this model's headline throughput feature and is
  enabled in the profile.
- **Throughput:** single request **~33–37 tok/s** decode; aggregate scales with
  concurrency — ~210 tok/s @ 8 concurrent, ~457 @ 16, ~680 @ 32, **~974 @ 48**.
  Healthy concurrency is **~16–32 simultaneous requests** (per-request rate holds
  ~25–35 tok/s through n=16, then trades latency for aggregate). The scheduler
  cap (`max_num_seqs=1024`) is not the bottleneck; the ~13.6 GiB KV pool is —
  only one full-context request fits in it, but typical agent requests
  use far less context, so dozens run concurrently. **Low concurrency (n=1–4) is
  MTP-overhead-dominated** and worse per-aggregate than n=8+; the model shines
  under batch load.
- **Reasoning effort is wired end to end** (Claude Code `effort` → vLLM
  `reasoning_effort` → GLM template `enable_thinking`), but the chat template
  offers effectively two levels — `high`, or `max` for everything else.
- **Engine floor:** vLLM ≥ 0.23.0 for `GlmMoeDsaForCausalLM`, the glm45/glm47
  parsers, and MTP, alongside transformers 5.x and flashinfer. The vLLM engine
  environment is shared across profiles, so the higher four-card INT4 floor below
  governs whichever version is actually installed.
- **This profile now declares `bfloat16` KV, and its context ceiling is
  unvalidated.** The KV-dtype constraint recorded for the four-card path below is
  a property of the same sparse attention, and `"fp8"` resolves to the very
  `fp8_e4m3` those backends reject, so an FP8 KV entry cannot start on the
  installed engine at all. Because a bf16 entry costs twice the bytes per token,
  the profile is set to 112K — half the previously measured 224K — and both
  numbers are engine-dependent. Treat the ceiling as provisional until a real
  decode confirms it; the eight-card launch needs the whole node, so it is
  sequenced after the four-card serve is confirmed.
- **FP8 is the only practical precision on H200 — FP4 is Blackwell-only.**
  Native FP4 tensor cores do not exist on Hopper (H200, CC 9.0); they arrived
  with Blackwell (B200/GB200/RTX PRO 6000). A `GLM-5.2-NVFP4` checkpoint exists
  (~459 GB vs 744 GB FP8 — would free ~285 GB for KV), but it **requires
  Blackwell**: on H200 vLLM can only load it through the Marlin software
  fallback, which is *unaccelerated* (no FP4 silicon, so likely slower than FP8,
  not faster) and *correctness-buggy* (NVFP4 Marlin assumes scales ≥0 and
  encounters negative ones). The tightness here is the 744 GB footprint plus MTP,
  not a quantization choice. The lever that frees headroom on H200 is **dropping
  MTP** (reclaims the draft model's weights and scratch for KV/context), trading
  its throughput benefit; FP4 becomes viable only on Blackwell cards. (NVFP4
  details: <https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/>;
  H200 = Hopper/FP8, B200 = Blackwell/FP4.)

**Deploy:**
```bash
imas-ambix agent download glm-5-2   # ~744 GB, run from sirius
imas-ambix agent serve glm-5-2      # eight cards; ~30 min weight load (GPFS-cold)
clive "..."                          # drive Claude Code against it (§4a)
```

### GLM-5.2 on four cards (INT4 AWQ)

**Profile:** `glm-5-2-int4` — vLLM native, TP=4, INT4 AWQ
(compressed-tensors/Marlin), 128K context (`max_total_tokens=131072`) at
`mem_fraction_static 0.90`.
**Weights:** `cyankiwi/GLM-5.2-AWQ-INT4` — 83 shards, ~447 GiB, at
`/work/projects/imas_gpu/agents/glm-5-2-int4/model`.
**MTP draft:** `CosmicRaisins/GLM-5.2-MTP-INT4` (~5.5 GiB, 3122 tensors) in the
`mtp-draft/` subdirectory of that model directory. AWQ requantisation damages the
integrated MTP head, so the draft is loaded as a separate model.
**Coexistence:** this serve holds **4 cards on port 18801** while the two-card
DeepSeek serve holds 18800 — 6 of the 8 cards in use, both endpoints live.

Deployment facts — four-card INT4 only (measured 2026-08-26):

- **The KV cache must be `bfloat16`.** GLM-5.2's sparse (DSA) attention has no
  FP8 KV kernel in vLLM: every candidate attention backend rejects `fp8_e4m3`,
  each reporting either that sparse attention is unsupported or that the KV dtype
  is. The FP8-KV throughput gain widely quoted for this model is an SGLang result
  and does not transfer to vLLM. It costs KV capacity — bf16 holds half the
  tokens per byte — and is worth re-testing when a later vLLM ships the kernel.
- **The accepted spelling is `bfloat16`.** `bf16` is rejected at argument parse.
- **vLLM 0.27.1 requires torch 2.13.0.** The wheel is compiled against that ABI;
  against torch 2.11.0 the bundled `deep_gemm` extension fails to import on an
  undefined `c10` symbol, and because the sparse-attention indexer depends on
  that extension the server refuses to start with "Sparse Attention Indexer CUDA
  op requires DeepGEMM support". `deep_gemm` additionally needs the CUDA 13
  runtime (`libcudart.so.13`, `libnvrtc.so.13`), which the environment carries
  under `site-packages/nvidia/cu13/lib` and which the generated serve script puts
  on `LD_LIBRARY_PATH` through its `nvidia/*/lib` glob. torchaudio and
  torchvision are not needed for serving and are not pinned.
- **MTP speculative decoding needs vLLM ≥ 0.27.0.** The community INT4 draft
  stores experts individually
  (`model.layers.78.mlp.experts.N.{gate,up,down}_proj.weight_packed`); a loader
  that expects a single fused `routed_experts` tensor raises a missing-key error
  on it. The 0.27.x loader rewrites the layer prefix to `mtp_block.` and fuses
  the per-expert weights itself, so this layout is the supported one.
- **The scheduler sequence cap is 64** — above the benchmark's maximum
  concurrency of 32, and low enough not to inflate CUDA-graph capture against a
  bf16 KV pool.
- **A SEPARATE draft checkpoint needs its own quantization config, and vLLM
  does not give it one.** Setting `speculative_model` to a distinct checkpoint
  makes vLLM construct the draft MTP module from the *target* model's config —
  including the target's quantization ignore list. Against a compressed draft
  that selects unquantized expert parameters while the checkpoint holds packed
  ones (`...experts.routed_experts.w13_weight_packed`, `w2_weight_packed`), so
  the load fails or silently builds the wrong carriers. The fix is to derive
  `model_config`, `load_config` and the quantization config from
  `speculative_config.draft_model_config` before the draft module is built, and
  the draft layer index must equal the target's `num_hidden_layers`.

  **No current profile hits this**, because every speculative profile here uses
  a method whose draft weights live in the target checkpoint (`mtp` for GLM,
  `dspark` for DeepSeek-V4) and none sets `speculative_model`. An
  implementation of the repair existed as a version-pinned monkey-patch of the
  private `LLMBaseProposer._create_draft_vllm_config`, wrapping the API server
  through `runpy`; it was dropped rather than carried, because a patch pinned to
  one engine version that raises on every other is a latent startup failure
  guarding a configuration nothing expresses. If a separate-draft checkpoint is
  ever adopted, re-derive the fix against the engine version in use and check
  first whether upstream has since fixed it.

**Deploy:**
```bash
imas-ambix agent download glm-5-2-int4                  # ~447 GiB + draft, from sirius
imas-ambix agent serve glm-5-2-int4 --port 18801        # four cards, beside DeepSeek
```

### Measuring serving throughput

Serving throughput is recorded with `imas-ambix agent bench`; saved runs land
under `~/.local/share/ambix/bench/`. A run is comparable only when it carries its
provenance — the serving configuration it ran against and the engine version —
and a draft-token acceptance rate, because a silently degraded speculator costs
throughput without raising an error. Comparison tooling over the saved runs is
still being built; read its flags from its own `--help` rather than from here.

## 6. Models we evaluated and rejected

### DeepSeek-V4-Pro — does NOT fit on the Group A 4×H200 reservation

**Repo:** `deepseek-ai/DeepSeek-V4-Pro`
**Spec:** 1.6T total / 49B activated MoE, FP4 experts + FP8 attention/dense,
~882 GB on disk (64 safetensor shards). CSA+HCA hybrid attention, 1M context.

**Why we did not add a profile:**
- Weights alone are 882 GB → 4×H200 = 561 GB VRAM is **321 GB short**, so a
  pure-GPU deployment with TP=4 is impossible.
- The SGLang DeepSeek-V4 cookbook explicitly requires **8 GPUs on H200**
  for the FP8 checkpoint and **16 GPUs across 2 nodes** for the original
  FP4 checkpoint with Marlin — i.e. a full `98dci4-gpu-0003` node, which
  Group A's reservation only owns half of.
- A KTransformers CPU-offload deployment would in principle have room
  (650 GB CPU + ~440 GB GPU after non-expert weights), but the CSA+HCA
  hybrid attention is not currently supported by `kt-kernel` and would
  require substantial engineering before it could be tried.

**When this could be revisited:** if Group A is granted the full 8-GPU
allocation on the node (1,120 GB aggregate VRAM, enough for the FP8
SGLang checkpoint with `--tp 8`). Until then, V4-Flash is the practical
DeepSeek choice — it delivers the same 1M-token context, the same MIT
licence, and ~110 tok/s decode on the same 4 GPUs.

## 7. Confluence Reference

GPU server documentation: https://confluence.iter.org/spaces/SDCC/pages/935667046/GPU+Server+-+98dci4-gpu-0003
(Requires ITER network authentication)
