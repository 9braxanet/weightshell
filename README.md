# weightshell

A shell and CLI for reading, writing and engineering neural network weights.

You point at a region of a checkpoint, look at it, change it, review the change, and commit
it. Every write is staged first. Every commit becomes a patch: a sparse delta plus the
commands and rationale that produced it, which can be undone, exported, diffed and replayed
on another copy of the same model. The original checkpoint is never modified in place.

The headline command is `doctor`, which scans a model and ranks surgical opportunities with a
suggested recipe for each. Underneath are 89 commands for addressing, inspecting, editing,
merging, extrapolating and running weights.

Version 0.1: human-operated, JAX compute core (CPU, 64-bit), no training. MIT license.

| Document | What it covers |
|---|---|
| [docs/MANUAL.md](docs/MANUAL.md) | the operator manual: a first session, the ideas, every command group with real output |
| [docs/RECIPES.md](docs/RECIPES.md) | worked procedures: loop removal, LASER, merges, task vectors, growth, tracing, steering, bisecting |
| [docs/REFERENCE.md](docs/REFERENCE.md) | every command's usage, generated from `help` |
| [DESIGN.md](DESIGN.md) | the specification, architecture, method basis and implementation notes |
| [docs/BACKLOG.md](docs/BACKLOG.md) | known issues and planned refactors |

## Install

Python 3.11 or newer. The core dependencies are jax (CPU), numpy, safetensors, rich and
prompt_toolkit.

```sh
git clone https://github.com/9braxanet/weightshell
cd weightshell
python -m venv .venv
.venv/bin/pip install -e ".[dev]"        # core + pytest
```

Optional extras: `.[mlx]` adds the mlx-lm runner (Apple silicon), `.[torch]` adds the
transformers runner and `.pt` checkpoints. With [uv](https://docs.astral.sh/uv/):
`uv venv .venv && uv pip install --python .venv/bin/python -e ".[dev]"`.

`ws` is installed as a console script; `python -m ws` is equivalent.

```sh
ws                                                        # interactive shell
ws -m model.safetensors stats layers.15.mlp.down_proj     # one command, stateless
ws -m base/ -m tuned/ compare base tuned --by layer       # several models
ws script session.ws                                      # replay a recorded session
```

The shell and the CLI parse the same argv and call the same function, so their output is
identical. One-shot CLI calls are stateless; multi-step edits use the shell or a script.

## Quick start

The repo ships `fixtures/tiny-qwen`, a 2-layer Qwen2-style transformer (hidden 64, 4 heads,
2 KV heads, 27 tensors, 107,072 parameters). This is real output:

```
ws> load fixtures/tiny-qwen
loaded tiny-qwen: safetensors, 27 tensors, 107,072 params, config.json (qwen2)
ws[tiny-qwen]> stats layers.*.mlp.down_proj
tensor                                    shape    norm        mean       std   kurtosis   sparsity   max|x|
────────────────────────────────────────────────────────────────────────────────────────────────────────────
model.layers.0.mlp.down_proj.weight   (64, 128)   4.515   4.892e-05   0.04988    0.07063         0%    0.191
model.layers.1.mlp.down_proj.weight   (64, 128)   4.586   0.0002123   0.05067    0.04093         0%   0.1981
ws[tiny-qwen]> spectrum layers.0.mlp.down_proj --fit
model.layers.0.mlp.down_proj.weight  (64, 128)  64 singular values  σ₁ = 0.9234  σ_min = 0.169  cond = 5.462
  █▇▇▇▇▇▆▆▆▆▆▆▆▆▅▅▅▅▅▅▅▅▅▅▄▄▄▄▄▄▄▄▃▃▃▃▃▃▃▃▃▃▃▂▂▂▂▂▂▂▂▁▁▁▁▁▁▁▁▁  (σ, largest → smallest)
  ESD power-law tail (CSN MLE, KS-minimised xmin): α = 6.742 ± 1.658  xmin = 0.5702  tail n = 12/64  KS = 0.1096
  verdict: under-trained — α > 6: under-trained / random-like tail (heuristic)
ws[tiny-qwen]> project-out layers.0.mlp.down_proj --pca 1
model.layers.0.mlp.down_proj.weight: removed 1 direction on the in axis; energy along them 4.18% → 4.44e-16%, ‖W‖ 4.515 → 4.419
staged: 8,192 elements (7.65%) in 1 tensor · ‖Δ‖₂ = 0.923 · use diff / commit
ws[tiny-qwen*]> commit -m "remove the top principal input direction of layer-0 down_proj"
committed 16c8000b: 1 tensors, 8,192 elements (7.65% of weights), ‖Δ‖₂ = 0.9234  — remove the top principal input direction of layer-0 down_proj
ws[tiny-qwen]> patch export 1 edit.wsp
exported 16c8000b → edit.wsp  (1 tensors, 8,192 elements, fraction 7.65%)
ws[tiny-qwen]> undo
undid 16c8000b: 1 tensors, 8,192 elements restored  (remove the top principal input direction of layer-0 down_proj)
ws[tiny-qwen]> save fixtures/tiny-qwen-edited
saved tiny-qwen → fixtures/tiny-qwen-edited  (2 files, 0 patches applied)
```

The manual's [first session](docs/MANUAL.md#1-your-first-session) walks through this loop
with `tree`, `heat`, `diff`, `history` and `redo` as well.

## What you can do

- **Address** any region: `layers.15.mlp.down_proj`, globs, NumPy slices, one attention head
  (`select heads layers.15 h=3`), one MLP unit, or a saved selection used as `@name`.
- **Read**: `tree`, `info`, `stats`, `top`, `hist`, `heat`, `outliers`, `spectrum --fit`
  (ESD power-law α), `rank`, `heads` (QK/OV circuits and behavioural scores), `compare`.
- **Write**, staged until `commit`: `set`, `scale`, `add`, `zero`, `noise`, `clip`,
  `project-out`, `lowrank`, `graft`, `merge` (linear, ties, dare, stock, soup, fisher), `quantize`.
- **Engineer** structure: `new`, `delete`, `resize`, `lora attach|merge|detach`, `loop`,
  `config set`, `pin` to protect weights from later edits.
- **Diagnose and operate**: `doctor`, `super-weights`, `alpha`, `dormant`, `directions`,
  `massive`, `remove-direction`, `laser`, `reinit-dormant`, `transplant`, `rank-one-edit`,
  `line-scale`, `bake-direction`. Recipes run as `--scan` (report only, the default) or
  `--apply` (staged).
- **Locate**: `trace` (causal tracing by activation patching, saved as `@trace`) and
  `importance` (Wanda or Fisher scores per weight, feeding `pin --importance` and Fisher merges).
- **Extrapolate**: `task-vector make|apply`, `extrapolate` (ExPO), `grow depth|width`,
  `evolve merge`.
- **Run and check** with a runner: `run`, `probe` (activations, attention, logit lens),
  `check` (a prompt set before and after the current patch).
- **Keep history**: `undo`, `redo`, `snapshot`, `rollback`, `record`, `script`,
  `patch export|apply|show|diff`, `blame` (which patches touched a region), `bisect`
  (which patch broke a metric).

`explain <recipe>` prints what each recipe does, its heuristic, the paper behind it, and when
it does and does not help.

## Patches

A committed patch is a directory or `.wsp` zip holding `patch.json` (id, model hashes before
and after, rationale, the commands, per-tensor stats, config and metadata changes) and
`delta/*.npz` with sparse or dense deltas. Deltas are stored exactly, so export and apply on
the same checkpoint restores the edited model bit for bit. Applying to a different checkpoint
checks every tensor's presence and shape and stages nothing unless all match.

## What is optional

Everything that only reads or writes weights works with the core dependencies. `run`, `probe`,
`check` and the activation-based recipes need a runner: mlx-lm (extra `mlx`), transformers
(extra `torch`), or the built-in jitted JAX forward pass for Llama/Qwen2-style checkpoints,
which is meant for tiny models and the tests. The mlx and torch runners are best effort and
not covered by the tests. `.pt` checkpoints need the `torch` extra.

## Layout and tests

```
ws/
  backend.py      the only module that imports jax: x64 on, jnp, to_host/from_host, PRNG keys
  cli.py shell.py front ends over the shared command registry in ws/commands/
  store.py address.py staging.py patch.py
  ops/            read spectrum heads write engineer diagnose surgery extrapolate doctor trace
  render/         tables hist heat
  runners/        base jax_runner mlx_runner torch_runner
tests/            synthetic models built in a temp dir; 135 tests, no network, no optional runners
```

```sh
.venv/bin/pytest -q
```

DESIGN.md §7 describes the architecture in full and §10 the backend choices (JAX x64, pure
jitted ops, Gram-matrix spectra, NumPy only at the I/O boundary).
