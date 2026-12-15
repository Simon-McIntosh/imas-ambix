# Agent Guidelines — IMAS Ambix

Repo-specific guardrails. An operator's own user-global rules in
`~/.agents/AGENTS.md` apply in full where that file exists — git safety,
parallel-agent safety, model selection, compute infrastructure, IMAS data
access, shell hygiene, test execution. That file is per account and is not
part of this repository, so the rules every account needs on the shared
cluster are stated here, in "Shared-cluster safety" below.

**`$ROOT` in this repository's guides is the main checkout**, the first entry
of `git worktree list`, whichever account holds it:

```bash
export ROOT=$(git worktree list --porcelain | awk 'NR==1{print $2}')
```

## Shared-cluster safety (binding, every account)

One account's SLURM jobs and processes include services other people depend
on: the model serve, its router, and other projects' databases. A command that
selects its own targets will one day select one of them.

- **Cancel jobs by id, never by selector.** `scancel -u`, a bare `scancel`,
  and `scancel --name/--state/--partition` without ids are banned. List first
  (`squeue -u "$USER" -h -o '%i %j %M %R'`), read the names and ages, then
  `scancel <id> <id>`.
- **A long-lived job is a service until proved otherwise.** Before cancelling
  a job, name what it serves. The serve and the router are stopped only
  through the procedure in `ops/lane-cycle/AGENTS.md`.
- **You can cancel only your own jobs.** A serve or router submitted by
  another account is that account's to stop; ask its owner.
- **Never kill by pattern.** No `pkill -f`, `killall`, or `pgrep | xargs kill`.
  Resolve to pids, print them with their command lines, then signal that list.
- **A destructive command prints what it did.** Never send the output of
  `scancel`, `rm`, `kill` or `find -delete` to `/dev/null`, and never cap it
  with `head`.
- **A recursive removal names one absolute path**, listed with `ls -la` and
  `du -sh` first. Never a variable that could be empty, a glob, or a project
  root. `/work/projects/imas_gpu` holds every model's weights.
- **Stage named paths only.** Never `git add -A`, `git add .`, `git stash`,
  `git reset --hard` or `git clean`.

## Git Workflow

**Primary branch: `main`.**  Trunk-based — all agent commits land directly on `main`.
Feature branches are only created by the user when preparing a PR.

Remotes:

| Remote | Repository | Purpose |
|--------|------------|---------|
| `origin` | [`Simon-McIntosh/imas-ambix`](https://github.com/Simon-McIntosh/imas-ambix) | Fork — daily development. GitHub Pages is off (lead, 2026-10-07); reckon serves `docs/` locally. The fork stays public, because GitHub keeps forks of a public repository public. |
| `upstream` | [`iterorganization/imas-ambix`](https://github.com/iterorganization/imas-ambix) | Canonical |

Routine flow:

```bash
git checkout main
git pull --no-rebase origin main
# ... edit ...
git add <specific-files>
git commit -m "type(scope): ..."
git push origin main
```

When the user asks for an upstream PR, only then create a feature branch:

```bash
git checkout -b feature/my-change
git push origin feature/my-change
gh pr create --repo iterorganization/imas-ambix --base main
```

## Python environment (binding, repo-wide)

Policy: one virtualenv per repository, at its root; agents keep it
current; every dependency change is durable and `pyproject.toml`-backed. The
repo-specific parts:

**Main checkout** — the project environment is `$ROOT/.venv`. Run plain `uv run <cmd>`, which
syncs that environment first; sync it directly with `uv sync` when it is stale,
incomplete, or absent. Bringing it up to date is agent work, not a blocker to
hand back — report only if the sync itself fails, with its output. Change
dependencies with `uv add` / `uv remove` (or by editing `pyproject.toml`) and
commit `pyproject.toml` together with `uv.lock`; never `pip install` into the
environment.

**Detached worktree** — point back at the main checkout's environment; a
worktree must never build its own. One environment here is ~70k filesystem
entries and ~1.8 GiB on GPFS, so a fleet each building one trips the storage
alert. An inherited `VIRTUAL_ENV` does not achieve the reuse (uv warns the path
does not match the project and creates `.venv` anyway):

```bash
UV_PROJECT_ENVIRONMENT="$ROOT/.venv" PYTHONPATH="$PWD" \
  uv run --no-sync pytest <targets>
```

`--no-sync` belongs to the worktree case only, because that environment is
shared with the main checkout and any concurrent workers. It is not how to run
in the main checkout.

## Provision a dispatched worktree at creation, not by remembering

The rule that a worktree reuses the main environment does not enforce itself, and
neither does the rule that it needs credentials. Measured on imas-codex
2026-09-05: eleven of eleven live worktrees carried `.env` **and** `.venv` as
symlinks into the main checkout — correct, and achieved entirely by coordinator
discipline. `reckon crew dispatch` creates the worktree and provisions neither; a
search of the dispatch machinery finds no symlink of either resource. So the
guarantee is one coordinator's memory, and the first forgetting costs either an
auth failure that reads as a bad credential or a second ~70k-entry environment.

**Bind provisioning to the moment that always happens.** Immediately after the
worktree exists and before the worker's first turn:

```bash
W=<worktree>; ROOT=<main checkout>
ln -s "$ROOT/.venv" "$W/.venv"                    # shared environment, never a copy
ln -sfn "$ROOT/maps" "$W/maps"                    # shared map development copy
while IFS= read -r rel; do                        # every .env in the checkout
  mkdir -p "$W/$(dirname "$rel")"
  ln -sfn "$ROOT/$rel" "$W/$rel"
done < <(cd "$ROOT" && find . -name '.env' -not -path './.venv/*' -printf '%P\n')
for f in <the repo's gitignored generated files>; do   # copy, never link
  mkdir -p "$W/$(dirname "$f")"; cp -n "$ROOT/$f" "$W/$f"
done
```

**A shared map directory is a shared environment, for the same reason.** The
private machine maps under `maps/` are developed in place and are gitignored, so
a worktree that carried its own copy would let two workers edit the same map in
two divergent trees. Every worktree therefore reaches the one development copy
through a `maps` symlink into the main checkout, exactly as it reaches `.venv`
and `.env`.

**A symlink to an owner-only file is the secure form, and `chmod` on the link
does nothing.** A symlink carries no meaningful mode of its own; access is
governed by the target. Linking every worktree at a single mode-600 `.env`
therefore gives each worker the parameters it needs without asking, while
leaving exactly one file on disk to protect — which is stronger than copying at
600, because a reclaimed or abandoned worktree cannot leave a credential behind.
Never copy, print, stage or commit the file.

**Link what must be shared; copy what must diverge.**

| Resource | Provision by | Why |
|---|---|---|
| every `.env` in the checkout | symlink | One owner-only secret on disk, identical everywhere, nothing left behind. |
| `.venv` | symlink | ~70k filesystem entries and ~1.8 GiB per copy on GPFS. |
| `maps/` | symlink | One private-map development copy, so two workers cannot diverge into two trees. |
| gitignored generated files | `cp -n` | Derived from *that tree's* own sources, so a worktree's copy is legitimately different. |

**Never symlink a generated file.** It fails in both directions. Reading, the
worktree sees the main checkout's copy rather than what its own edited sources
imply, so its tests measure the wrong tree. Writing is worse: a regeneration in
the worktree writes *through* the link and replaces every peer worker's copy with
one node's in-progress change. That is the `uv sync`-from-a-worktree hazard in a
new costume — a worktree mutating a shared resource under peers who did not ask.

**Add a bare `.venv` to `.gitignore`, not only `.venv/`.** A trailing-slash
pattern matches directories only, so the main checkout's real directory is
ignored while the worktree symlink is not, and every provisioned worktree then
reports one untracked entry. An identical dirt count across unrelated trees is
the tell that it is provisioning rather than work.

**Verify rather than assume, and sample late** — a worktree read seconds after
dispatch has not finished being provisioned:

```bash
for w in <worktree-root>/*/*; do
  printf '%-46s venv=%s env=%s maps=%s\n' "$w" \
    "$(readlink "$w/.venv" >/dev/null 2>&1 && echo link \
       || (test -d "$w/.venv" && echo REAL-DIR-BAD) || echo none)" \
    "$(readlink "$w/.env" 2>/dev/null \
       || (test -f "$w/.env" && echo REAL-FILE-BAD) || echo none)" \
    "$(readlink "$w/maps" 2>/dev/null \
       || (test -d "$w/maps" && echo REAL-DIR-BAD) || echo none)"
done
```

`REAL-DIR-BAD` and `REAL-FILE-BAD` are the two failures this check exists to
catch: a duplicated environment, and a copied secret. A `maps` reading
`REAL-DIR-BAD` is the third: a worktree that grew its own copy of the map tree
instead of reaching the shared development copy.

**Sandbox tier decides what a worker can self-provision, so pre-placement is
mandatory rather than belt-and-braces for read-only roles.** A `review` or
`investigate` worktree resolves to a read-only sandbox and cannot run a
provisioning step at all. On imas-codex those roles additionally cannot open a
database session, so a live query routed there fails before it starts and the
failure reads as a credential fault — which is exactly the symptom a missing
`.env` link produces, and why the two must not be confusable.

## Compute placement (binding): nothing heavy on the login node

**The login
node (`98dci4-srv-1006`) runs editors, git, reckon, file reads and unit tests
that finish in seconds. Every other run goes to SLURM.** Heavy means: any pytest
that opens real corpus data under `/work/projects/imas_gpu/`, a statistics or
census pass over shots, checkpoint scoring, training, benchmarks, corpus scans,
video rendering, and anything expected to run longer than about ten seconds of
CPU. Measured 2026-09-06: two worker nodes running such passes on the login node
drove its load average to 16.9 and the lead stopped them.

CPU work: a `*_debug` partition — `all_debug` by default, `sun_debug` for
IO-heavy corpus reads — with `--time` at or under one hour (a longer request
pends forever on `PartitionTimeLimit`), `export TMPDIR=/tmp` on the node, never
`--mem=0`. GPU work: `betelgeuse` under the reservation rules in
`imas_ambix/agent/AGENTS.md` and `imas_ambix/spine_bench/AGENTS.md`.

```bash
srun --partition=all_debug --time=00:59:00 --cpus-per-task=4 --mem=32G \
  bash -lc 'export TMPDIR=/tmp; unset -f uv; cd "$PWD"; \
    UV_PROJECT_ENVIRONMENT=$ROOT/.venv PYTHONPATH=$PWD \
    command uv run --no-sync pytest -p no:cacheprovider <targets>' > <log> 2>&1; echo EXIT=$?
```

**`unset -f uv` and `command uv` are load-bearing, not decoration.** The compute
node's login shell defines `uv` as a wrapper **function** that injects its own
`--no-sync`, so an explicit `--no-sync` becomes the second one and uv exits 2
before pytest collects anything. The error names a duplicated flag, which reads
like a mistake in your own command line, so the usual reaction is to remove the
flag you can see rather than to bypass the wrapper you cannot. Unsetting
`UV_NO_SYNC` does nothing, because the injection is in a shell function and not
in the environment. Measured 2026-09-07: a worker lost two attempts and hit its
stop fence on exactly this, in a wave where four sibling nodes passed the same
gate using the form above.

A worker whose done-when names no partition still runs its heavy gate this way
and says so in the manifest. A coordinator names the partition in every heavy
node's done-when, and treats a heavy gate that ran on the login node as a scope
defect: stop, redispatch, never accept the evidence.

## Whole-tree lint gate

`uv run --no-sync ruff check imas_ambix tests` exits 0 and may be used as a
done-when measure for a worker node. Keep this whole-tree gate green; do not
silently replace it with a check limited to the files changed by one node.

The commented `per-file-ignores` in `pyproject.toml` preserve established
mathematical notation and standard PyTorch notation. Naming rules covered by
those entries are convention exemptions rather than lint violations: keep the
scientific or framework meaning explicit instead of renaming symbols merely to
satisfy a generic naming rule.

## Machine map bundles (GHCR)

The machine maps under the gitignored `maps/<machine>/` are released to GHCR
with `imas-ambix maps release <machine>`, fetched with `imas-ambix maps pull
<machine>`, and inspected with `imas-ambix maps status <machine>`, all through
`imas_ambix/maps_cli.py`.

- **A coordinator calls `release` at each landing that changed a bundle.** The
  automatic call carries no flags: in candidate state it increments the
  candidate, and on a stable release it starts a patch candidate. The push is
  skipped when the tree digest is unchanged, so a landing that touched no map
  costs no push. A stable release is promoted with `--final`, and a release
  line's `v1.0.0` is kept for a validated map.
- **Declare any write into a machine directory as an absolute main-checkout
  path** (`$ROOT/maps/jt-60sa/<file>`), never a
  relative `maps/...` path. The `maps/` directory reaches the real tree through
  a symlink, so a relative write path resolves inside the worker's worktree and
  leaves the real tree read-only under the write fence.
- **`release` creates no git tag.** Both packages take their version from git
  tags, so a map tag in git would become a package version.

## Plans & docs (reckon — HTML-first)

All plans **and** non-plan structured docs (RCAs, incident reports,
SDCC/ops tickets, reviews, explainers, dashboards) live under
[`docs/`](docs/) as **HTML** — never markdown (markdown only for READMEs /
brief prose). State lives **in the plan's own HTML** — `<meta name="plan-*">`
scalars in the head + `data-reckon` section elements in the body; there are
**no per-plan sidecar JSON files**. Agents edit the plan file directly
(reckon MCP tools / `reckon-edit` for version-safe writes, or by hand with a
bypass note) — the HTML *is* the store, not a separate state object (migrated 2026-05-27 — `docs/state/<project>/index.json` keeps
only project config: sprints, milestones, timeline).

Use the reckon skills — do not hand-edit `docs/*.html`:

| Intent | Skill |
|---|---|
| New plan **or** non-plan doc (RCA, ticket, explainer → `reckon-type=doc`) | `reckon-create` |
| Edit / lock decision / followup / sprint / archive | `reckon-edit` |
| Implement plan work + record outcomes + collapse-on-landing | `reckon-build` |
| Read-only status / health audit | `reckon-status` |
| Set up / refresh reckon infra | `reckon-sync` |

State mutations go through the reckon MCP tools (or `POST /plan/...`); if
the MCP server is down, still author the HTML via `reckon-create` and
apply state changes once it reconnects — **never fall back to markdown.**
Closure: a shipped section collapses to a 2-4 line landed-summary on the
evergreen with full detail archived under `docs/archive/` (reckon-build §5b);
plans retire via `reckon-edit`. Full architecture:
[`~/Code/reckon/AGENTS.md`](~/Code/reckon/AGENTS.md).

## GPU server, model serving & the agent CLI

All guidance for the **GPU server (8×H200), SLURM access, the `imas-ambix
agent` CLI, model profiles, serving (GLM-5.2, DeepSeek-V4-Flash, …), and the
`clive` launcher** lives next to that code, in
[`imas_ambix/agent/AGENTS.md`](imas_ambix/agent/AGENTS.md). Agentic tools read
it automatically when working under `imas_ambix/agent/`. Look there for:
hardware specs, the SLURM submission pattern and CPU/GPU sizing, storage paths,
`imas-ambix agent {list,info,download,serve,status,key,clive}`, per-model
deployment notes and memory budgets, and the `clive` interactive-harness setup.

Cycling the serving lane — pause admission, relaunch the engine, resume — is its own bounded procedure: [`ops/lane-cycle/AGENTS.md`](ops/lane-cycle/AGENTS.md).

## Physics-spine benchmark (perf + quality, incl. H200/GPU policy)

The equilibrium-engine benchmark — how to run the frozen CPU metric on SLURM,
the GPU-capable inventory, and the **binding H200 capability-demonstration
policy** (reservation, CUDA-jaxlib install, `scripts/fsa_gpu_capability.py`) —
lives next to that code, in
[`imas_ambix/spine_bench/AGENTS.md`](imas_ambix/spine_bench/AGENTS.md). Read it
before running or extending any benchmark.
