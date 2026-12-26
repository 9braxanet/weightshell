# weightshell — design

A shell and CLI for reading, writing and engineering neural network weights. Built for an operator, not a library user: every command shows what it did, every write is staged before it is applied, and every applied edit is a patch that can be undone, saved, diffed and replayed.

Version 0.1 scope: human-operated. LLM assistance (`ask`) is a later addition.

---

## 1. Principles

1. **Address, then verb.** Tensors are named by path; commands are verbs applied to paths. `stats layers.15.mlp.down_proj` reads like a sentence.
2. **Nothing is written silently.** Writes go to a staging area. `diff` shows the staged change; `commit` applies it. `undo` always works.
3. **Edits are objects.** An applied edit is a patch (sparse delta + metadata + rationale). Patches are saved, listed, replayed on other checkpoints, and exported for an external gate.
4. **Show, don't just compute.** Tables, histograms and heatmaps render in the terminal. Numbers come with context (fraction of weights touched, norm before/after).
5. **Lazy and safe with large models.** A 1.5B safetensors model opens in seconds; tensors load on demand; the original file is never modified in place — `save` writes a new checkpoint.
6. **Scriptable.** Every shell command is also `ws <command> ...` from the terminal, with identical output, so sessions can be reproduced and tested.
7. **Surgery first, primitives underneath.** The tool's purpose is surgical engineering and extrapolation of weights. The headline commands are `doctor` (scan a model, rank the surgical opportunities) and one-command recipes that encode current weight-space methods (§4.6). Each recipe runs as `--scan` (where, what, expected effect, nothing written) before `--apply` (staged like any write). Primitives (§4.3) exist so an operator can go off-recipe.
8. **Every recipe explains itself.** `explain <recipe>` prints what it does in three sentences, the heuristic it rests on, the paper it comes from, when it helps, and when it does not.

## 2. Supported checkpoints

| Format | Read | Write | Notes |
|---|---|---|---|
| safetensors (single file or sharded with index.json) | yes | yes | primary; Hugging Face and MLX layouts, config.json read if present |
| PyTorch `.pt` / `.pth` state dicts | yes | yes | via torch if installed; otherwise error with a clear message |
| NumPy `.npz` | yes | yes | for tiny experiments |
| Directory of the above | yes | yes | |

Tensor dtypes: fp32, fp16, bf16, int8/uint8 (quantised tensors are shown as such; arithmetic edits require dequantising, which is explicit: `dequant`). Internally tensors are jax arrays (JAX on the CPU, 64-bit mode on); edits are computed in float64 (x64 mode) and cast back to the tensor dtype on commit, so patch deltas are exact.

## 3. Addressing

- Dotted paths as stored in the checkpoint, with the common prefix (`model.`) optional: `layers.15.mlp.down_proj.weight` ≡ `model.layers.15.mlp.down_proj.weight`. `.weight` is optional when unambiguous.
- Globs: `layers.*.self_attn.q_proj`, `layers.1[0-9].*`.
- Slices in NumPy syntax: `layers.15.mlp.down_proj[:, 100:164]`, `embed[0:1000]`.
- Named selections: `select heads layers.15 h=3` resolves to the q/k/v/o slices of one attention head using `config.json` (num_attention_heads, num_key_value_heads, head_dim); `select neuron layers.15 i=842` resolves to the gate/up rows and down column of one MLP unit.
- A selection can be saved: `sel loopdir = layers.15.mlp.down_proj[:, 100:164]` and reused as `@loopdir`.

## 4. Commands

### 4.1 Session
| Command | Effect |
|---|---|
| `load <path> [--as name]` | open a checkpoint (lazy); multiple models can be open, one is current |
| `models`, `use <name>` | list / switch |
| `save <path> [--patched-only]` | write current state (original + committed patches) as a new checkpoint |
| `snapshot <name>`, `rollback <name>`, `snapshots` | named states of the session |
| `history`, `undo`, `redo` | edit history |
| `blame <sel>`, `bisect --metric <cmd> \| --set prompts` | provenance: which patches touched a region; which patch first broke a metric |
| `script <file>`, `record <file>` / `stop` | run / record a command file |
| `help [cmd]`, `quit` | |

### 4.2 Read
| Command | Shows |
|---|---|
| `tree [path] [--depth n]` | module hierarchy with shapes, dtype, parameter counts, % of total |
| `info <sel>` | shape, dtype, storage, min/max/mean/std, norm, zeros, NaN/Inf count |
| `stats <sel> [--by row\|col]` | per-tensor or per-row/column table: norm, mean, std, kurtosis, sparsity |
| `top <sel> [-n 20] [--by abs\|value\|rownorm\|colnorm]` | largest entries or rows/columns with indices |
| `hist <sel> [--bins 40] [--log]` | terminal histogram |
| `heat <sel> [--rows 48 --cols 96] [--abs]` | terminal heatmap of a (downsampled) slice, colour-scaled, with axis indices |
| `outliers <sel> [--k 20]` | channels whose magnitude exceeds k× the median (massive-activation / salient-channel candidates) |
| `spectrum <sel> [--fit]` | singular values; with `--fit`, power-law exponent α of the ESD tail (Clauset–Shalizi–Newman MLE) and a verdict band |
| `rank <sel> [--energy 0.99]` | effective rank and energy curve |
| `heads <layer>` | per-head norms of Q, K, V, O and the QK and OV circuit norms; `heads <layer> --head h --qk\|--ov` prints the composed matrix stats |
| `compare <modelA> <modelB> [path] [--by layer]` | relative Frobenius change, cosine, changed-fraction per tensor or per layer; sorted |
| `diff` | the staged (uncommitted) edit, as a change summary |
| `patches`, `patch show <id>` | committed patches |

### 4.3 Write (all staged until `commit`)
| Command | Effect |
|---|---|
| `set <sel> <value\|expr>` | assign a constant or an expression over the selection (`x * 2`, `np.clip(x, -1, 1)`) |
| `scale <sel> <k>` | multiply |
| `add <sel> <k>` / `add <sel> @tensor` | add constant or tensor |
| `zero <sel>` | set to zero |
| `noise <sel> --std s [--seed n]` | add Gaussian noise |
| `clip <sel> <lo> <hi>` | clip |
| `project-out <sel> --dir <vector-spec>` | remove a direction: `W ← W − (W v) vᵀ` on the chosen axis; vector from a file, a column of another tensor, or `--pca k` of the selection |
| `lowrank <sel> <k>` | replace with best rank-k approximation |
| `graft <src-model:sel> <dst-sel>` | copy a tensor region (shapes must match; `--allow-resize` pads/crops) |
| `merge <models…> [path] --method linear\|ties\|dare\|stock\|soup\|fisher --weight w` | merge into current (fisher needs an `importance` scan of every model) |
| `quantize <sel> --bits 4\|8 --group 64` / `dequant <sel>` | explicit quantisation round-trips |
| `commit [-m "rationale"]` / `discard` | apply or drop the staged edit |

### 4.4 Engineer
| Command | Effect |
|---|---|
| `new <path> <shape> [--init zeros\|normal\|identity]` | add a tensor |
| `delete <path>` | remove a tensor |
| `resize <sel> <shape> [--pad 0\|--crop]` | change a dimension |
| `lora attach <sel> --rank r` / `lora merge` / `lora detach` | adapter management on a tensor |
| `loop <layer-range> --k K`, `loop --clear` | record (or remove) a repeat-block specification in the checkpoint metadata (`weightshell.loop = {start, end, k}`); does not change tensors. The jax runner follows it and labels activations per pass; mlx and torch refuse to load a model that carries one; `grow depth` shifts it past an inserted block or refuses to split it; saving to .npz/.pt warns that metadata is dropped |
| `config show\|set key value` | view / edit config.json entries |

### 4.5 Check (requires a runnable model; optional dependency)
| Command | Effect |
|---|---|
| `run "<text>" [--max-tokens n]` | generate with the current (patched) weights |
| `probe "<text>" [--layers a:b] [--what act\|attn\|logitlens]` | activation norms per layer, attention patterns per head, or logit-lens top tokens per layer |
| `check [--set file] [--before snapshot]` | run a prompt set before and after the current patch; report accuracy / loss / token-limit hits side by side |

Runners: `mlx` (via mlx-lm, for Qwen/Llama-family safetensors), `torch` (transformers) and the built-in `jax` runner (a jitted forward for tiny Llama/Qwen2-style checkpoints; `numpy` is kept as an alias of its old name). `get_runner` tries mlx → torch → jax. If none can load the model, these commands explain how to enable one; everything else works without them.

### 4.6 Surgery and extrapolation (the headline)

All recipes: `--scan` reports candidates and expected effect without writing; `--apply` stages the edit; both print the fraction of weights touched. Recipes that need activations (marked ▲) use a runner and a small prompt set (`--prompts file`, default: a built-in neutral set); the rest work from weights alone. Output of every scan is a ranked table with a one-line rationale per row.

#### `doctor [--deep] [--prompts file]`
Runs every weight-only scan (and ▲ scans when a runner is available) and prints one ranked list of surgical opportunities, each with: site, finding, suggested recipe, expected effect, confidence (heuristic). Example rows: "layers.15,19 mlp.down_proj share a dominant output direction active on repeated text → `remove-direction` (loop fix)"; "layers.3–6 mlp.down_proj α < 2 → candidates for `laser`"; "4 super weights found (layers.2.mlp.down_proj[3,1021] …) → protect: `pin`"; "312 dormant MLP units in layers 20–27 → `reinit-dormant`". `doctor` writes nothing.

#### Diagnostics (weight-only unless ▲)
| Command | Finds | Basis |
|---|---|---|
| `super-weights [--k 6]` | the handful of individual weights whose removal collapses the model (largest-magnitude entries in early-layer down projections, confirmed ▲ by activation spikes) | Yu et al. 2024 |
| `outliers`, `massive ▲` | outlier weight channels; massive activations and attention sinks | Sun et al. 2024; Xiao et al. 2023 |
| `alpha [path]` | per-matrix heavy-tailed exponent α; flags α < 2 (over-correlated / over-fit) and α > 6 (under-trained) | Martin & Mahoney |
| `dormant ▲ [--tau 0.025]` | MLP units whose normalised activation is near zero on the prompt set | Sokar et al. 2023 |
| `directions ▲ <layer> --contrast A B` | the difference-of-means direction between two prompt sets (e.g. looping vs non-looping, refusing vs complying) and which matrices write it | Arditi et al. 2024; Takehi et al. 2026 |
| `heads ▲ <layer> --score induction\|copy\|prev` | per-head behavioural scores on synthetic sequences | Elhage et al. / Olsson et al. |

#### Surgery
| Command | Does | Basis |
|---|---|---|
| `remove-direction <sel> --dir <spec>` | orthogonalises the chosen matrices against a direction (`W ← W − v vᵀ W` or on the output axis), so the model can no longer write it. The loop fix and refusal ablation are this with different directions. `--scan` shows the energy each matrix holds along v | Arditi et al. 2024; Takehi et al. 2026 |
| `laser [sel] [--layers a:b] [--types mlp.down_proj] [--keep 0.1..0.9] ▲optional` | layer-selective rank reduction: replaces a matrix with a low-rank truncation; `--scan` sweeps layers × keep-fractions and ranks by α-change (weight-only) or by loss on the prompt set (▲) | Sharma et al. 2023 |
| `pin <sel>`, `pin --importance [--top-frac f \| --top n]` | marks weights as protected: any later recipe or quantisation that would change them refuses unless `--force`; `--importance` pins the top-scored weights of the last `importance` scan | Yu et al. 2024 |
| `reinit-dormant ▲ [--layers] [--tau]` | re-initialises dormant units' input weights and zeroes their output weights (function-preserving at the moment of reset) | Sokar et al. 2023; Dohare et al. 2024 |
| `transplant <src-model:layer.head> <dst layer.head>` | copies one attention head (q, k, v, o slices) between models of the same geometry; `--scan` compares head scores first | — |
| `rank-one-edit <layer> --key @vec --value @vec` | ROME-style rank-one update to an MLP down projection so that key k maps to value v, with a least-squares preservation term over a sample of keys | Meng et al. 2022 |
| `line-scale [--start 0.0 --end 1.0]` | LiNeS: scales a task vector or patch linearly with depth (shallow layers kept near base, deep layers kept near fine-tune) | Wang et al. 2024 |

#### Extrapolation
| Command | Does | Basis |
|---|---|---|
| `task-vector make <base> <tuned> [--name]` / `task-vector apply <name> --scale k` | τ = θ_tuned − θ_base as a first-class object; apply with any scale, including negative (forgetting) and sums of several | Ilharco et al. 2022 |
| `extrapolate <base> <tuned> --alpha a` | ExPO: θ = θ_tuned + a (θ_tuned − θ_base), stepping *beyond* the fine-tune along its own direction; `--scan` sweeps a on a prompt set ▲ or reports norm growth per layer | Zheng et al. 2024 |
| `merge --method linear\|ties\|dare\|stock\|soup\|fisher` | the standard merges with their pruning/rescaling rules, plus Fisher-weighted averaging from `importance` scores; `--scan` reports parameter sign conflicts (TIES) before merging | Yadav 2023; Yu 2023; Jang 2024; Wortsman 2022; Matena & Raffel 2022 |
| `grow depth --copy a:b --at c` | depth up-scaling: duplicates a block range and inserts it (SOLAR); records the loop/duplication in metadata | Kim et al. 2023 |
| `grow width <sel> --to n` | function-preserving widening of an MLP (Net2Net: duplicate units, halve their output weights) | Chen et al. 2015 |
| `loop <block> --k K` | (from §4.4) repeat-block specification for latent recursion runners | Dehghani 2018; Bae 2024 |
| `evolve merge <models…> --metric <cmd> --gens n` | evolutionary search over per-layer merge coefficients, fitness from a user-supplied metric command; results are patches | Akiba et al. 2024 |
| `trace "<prompt>" [--target t] [--corrupt a:b \| --against p2] [--what resid,attn,mlp] [--heads L] [--positions span,last\|all]` | causal tracing by activation patching on the jax runner; recovery per layer × site; the best cells become the `@trace` selection | Meng et al. 2022; Heimersheim & Nanda 2024 |
| `importance [sel] --method wanda\|fisher [--prompts f]` | per-weight scores (|W|·‖input‖ from a forward pass, or squared loss gradients via `jax.grad`), kept in the session; feeds `pin --importance` and `merge --method fisher` | Sun et al. 2023; Matena & Raffel 2022 |
| `bake-direction <sel> --dir v --coef c` | compile a steering vector into weights: bias shift when the matrix has a bias, otherwise a rank-one update c·v̂⊗μ/(μ·μ) on the mean input μ | Turner et al. 2023 |
| `blame <sel>` | committed patches that touched a region: elements and ‖Δ‖ inside it, rationale, first command | — |
| `bisect --metric <cmd> \| --set prompts [--good i --bad j]` | binary search over the patch history for the first patch that turns a metric bad; later patches are reverted temporarily per probe | — |

#### What a recipe prints on `--apply`
```
laser  layers.4.mlp.down_proj  keep=0.35   (rank 8960→3136)
  before  α=1.71  ‖W‖=412.3   after  α=2.08  ‖W‖=398.9   Δ=3.2% of entries≠0 … 100% touched
  basis   Sharma et al. 2023 — reducing high-order components of late MLP matrices can improve reasoning
  staged · diff / commit -m "…" / discard
```

## 5. Patches

A patch is a directory or `.wsp` zip:
```
patch.json      {id, created, model_hash_before, model_hash_after, rationale, commands[], stats{tensors, elements, fraction, l2_delta}}
delta/          sparse deltas per tensor: indices + values (npz), or dense when >25% of the tensor changed
```
`patch export <id> <file>`, `patch apply <file> [--dry-run]`, `patch diff <a> <b>`. Replaying a patch on a different checkpoint checks shapes and reports the overlap. A `fraction` field makes sparsity caps trivial for an external gate.

## 6. Display conventions

- Tables via `rich`; numbers shown with 4 significant figures; large counts with thousands separators.
- Heatmap: blue–white–red diverging scale for signed values, white–red for `--abs`; downsampling by block mean; row/column index ticks printed.
- Histogram: unicode bars, log-count option.
- Every write command prints a one-line staging summary: `staged: 131,072 elements (0.016%) in 2 tensors · ‖Δ‖₂ = 3.21 · use diff / commit`.
- Errors say what was expected: `layers.99 not found; layers.0–27 exist`.

## 7. Architecture

```
weightshell/
├── pyproject.toml           deps: jax (compute backend, CPU), numpy (I/O boundary), safetensors, rich, prompt_toolkit; extras: mlx (mlx, mlx-lm), torch, metal (jax-metal, experimental)
├── README.md
├── DESIGN.md
├── ws/
│   ├── __init__.py
│   ├── backend.py           the only jax import: enables x64, exposes jnp, to_host/from_host, PRNG keys
│   ├── __main__.py          `python -m ws` → shell;  `python -m ws <cmd>` → CLI
│   ├── cli.py               one-shot front end: `ws -m model/ <command>`; shares the parser and command registry with the shell
│   ├── shell.py             prompt_toolkit REPL: completion (commands, paths, flags), history, multi-model prompt
│   ├── store.py             checkpoint abstraction: lazy tensor access, formats, sharding, config.json, hashing, save
│   ├── address.py           path/glob/slice parser, named selections, head/neuron resolvers
│   ├── staging.py           staged edit, commit/undo/redo, snapshots, patch creation
│   ├── patch.py             patch format, export/apply/diff
│   ├── commands/            command registry: one module per group (session, read, write, engineer, check, diagnose, surgery, extrapolate, circuits, provenance); `common.py` shared helpers
│   ├── ops/
│   │   ├── read.py          info, stats, top, outliers, rank, compare
│   │   ├── spectrum.py      SVD, ESD power-law fit (CSN MLE with KS-minimised xmin)
│   │   ├── heads.py         head slicing, QK/OV composition
│   │   ├── write.py         set/scale/add/zero/noise/clip/project-out/lowrank/graft/merge/quantize
│   │   ├── engineer.py      new/delete/resize/lora/loop/config
│   │   ├── diagnose.py      super-weights, alpha, dormant, directions, massive, head scores
│   │   ├── surgery.py       remove-direction, laser, pin, reinit-dormant, transplant, rank-one-edit, line-scale
│   │   ├── extrapolate.py   task vectors, ExPO, merges (linear/ties/dare/stock/soup), grow depth/width, evolve merge
│   │   ├── trace.py         recovery, wanda scores, fisher merge, bake-direction delta, patch/region overlap
│   │   └── doctor.py        runs the scans, ranks opportunities, suggests recipes
│   ├── explain.py           `explain <recipe>`: text + basis for every recipe
│   ├── render/
│   │   ├── tables.py
│   │   ├── hist.py
│   │   └── heat.py
│   └── runners/
│       ├── base.py          interface: generate, activations, attention, logit lens
│       ├── jax_runner.py    built-in jitted forward (RMSNorm, RoPE, GQA, SwiGLU, weightshell.loop) with activation patching, fisher_diag (jax.grad) and matrix_inputs; numpy_runner.py = alias
│       ├── mlx_runner.py    optional
│       └── torch_runner.py  optional
└── tests/
    ├── fixtures.py          builds tiny synthetic models (MLP, 2-layer transformer with config.json) in safetensors/npz/pt
    ├── test_address.py
    ├── test_store.py
    ├── test_staging.py      stage → diff → commit → undo → redo → snapshot/rollback
    ├── test_ops_read.py
    ├── test_ops_write.py    project-out removes the direction; lowrank rank; graft shapes; merge methods
    ├── test_spectrum.py     α recovered on synthetic heavy-tailed matrices
    ├── test_patch.py        export/apply round trip; apply to a different checkpoint reports mismatch
    ├── test_surgery.py      remove-direction leaves W v ≈ 0; laser rank; pin blocks edits; reinit-dormant is function-preserving on a synthetic activation set; rank-one-edit maps key→value
    ├── test_extrapolate.py  task-vector make/apply round trip; ExPO alpha=0 is identity; ties/dare/stock on synthetic models; grow depth/width preserve function on a tiny MLP
    ├── test_doctor.py       doctor ranks a planted loop direction, planted super weight and planted dormant units at the top
    ├── test_runner.py       runner selection and the no-runner message; jitted forward on the fixture
    ├── test_backend.py      ops return jax arrays and never mutate inputs; x64 on and patch round trip bit-exact; jitted runner matches a NumPy reference forward; RNG deterministic per seed
    ├── test_loop.py         pass-aware activations; stale/malformed loop specs refused; loop --clear; save warning; grow depth remaps or refuses
    ├── test_circuits.py     blame per region; bisect finds the breaking patch and restores state; importance → pin / fisher merge; trace recovers exactly; bake-direction bias and rank-one paths
    └── test_cli.py          CLI and shell produce identical output for a command script
```

## 8. Method basis (verified 13 Nov 2026)

| Method | Paper |
|---|---|
| Direction removal / refusal ablation | Arditi et al., Refusal in LMs is mediated by a single direction — [arXiv:2406.11717](https://arxiv.org/abs/2406.11717) |
| Loop-direction removal in a small LM | Takehi, Teoh, Zhang, Khattab, Sparks of Weight-Space Programming (Nov 2026) — [blog](https://rikiyat.github.io/blog/weight-space-programming/) |
| LASER | Sharma et al., The Truth is in There — [arXiv:2312.13558](https://arxiv.org/abs/2312.13558) |
| Super weights | Yu et al., The Super Weight in LLMs — [arXiv:2411.07191](https://arxiv.org/abs/2411.07191) |
| Massive activations | Sun et al. — [arXiv:2402.17762](https://arxiv.org/abs/2402.17762) |
| Heavy-tailed α | Martin & Mahoney — [arXiv:1810.01075](https://arxiv.org/abs/1810.01075) |
| Dormant neurons | Sokar et al. — [arXiv:2302.12902](https://arxiv.org/abs/2302.12902) |
| Rank-one editing | Meng et al., ROME — [arXiv:2202.05262](https://arxiv.org/abs/2202.05262) |
| LiNeS | Wang et al. — [arXiv:2410.17146](https://arxiv.org/abs/2410.17146) |
| Task arithmetic | Ilharco et al. — [arXiv:2212.04089](https://arxiv.org/abs/2212.04089) |
| ExPO | Zheng et al., Model Extrapolation Expedites Alignment — [arXiv:2404.16792](https://arxiv.org/abs/2404.16792) |
| TIES / DARE / Model Stock / Model soups | [2306.01708](https://arxiv.org/abs/2306.01708) · [2311.03099](https://arxiv.org/abs/2311.03099) · [2403.19522](https://arxiv.org/abs/2403.19522) · [2203.05482](https://arxiv.org/abs/2203.05482) |
| Depth up-scaling | Kim et al., SOLAR — [arXiv:2312.15166](https://arxiv.org/abs/2312.15166) |
| Function-preserving growth | Chen et al., Net2Net — [arXiv:1511.05641](https://arxiv.org/abs/1511.05641) |
| Evolutionary merging | Akiba et al. — [arXiv:2403.13187](https://arxiv.org/abs/2403.13187) |

## 9. Non-goals for 0.1
- Training or gradient computation.
- Automatic edits chosen by an LLM (`ask` is 0.2).
- A GUI.

## 10. Implementation notes

### Backend

The compute backend is **JAX on the CPU** (`jax.numpy` everywhere; the CPU build of `jax` is
a core dependency). `ws/backend.py` is the only module that imports jax — it switches on
64-bit mode (`jax_enable_x64`) before any array exists and exposes `jnp`, `jit`, `to_host` /
`from_host`, and the PRNG helpers (`key(seed)`, `split`). Every other module, the runners
included, imports from there.

- **x64.** Statistics follow NumPy's float64 conventions and patch deltas are float64 for F32
  tensors (float32 for F16/BF16, int64 for integers), so `old + delta` and `new − delta` are
  exact after the cast back and a patch round trip is bit-exact (`tests/test_backend.py` and
  `tests/test_patch.py` check the hashes).
- **Pure, jitted ops.** Tensors are immutable jax arrays; region writes go through `.at[idx].set`.
  Every function in `ws/ops/` takes arrays and returns new arrays, and the hot paths are
  `jax.jit`-compiled: `lowrank` / `laser`, `project-out` / `remove-direction`, task-vector
  arithmetic and ExPO, the merges (linear / ties / dare / stock / soup), `line-scale`,
  `grow width`, `quantize` / `dequant`, the QK / OV compositions and the runner's whole
  forward pass. Shapes are static per call, so the first use of an op on a new tensor shape
  pays a compile (tens to hundreds of milliseconds); later calls on the same shape do not.
  The first command of a session also pays JAX's import time (about a second).
- **Spectra.** Singular values that are only *read* (`spectrum`, `rank`, `alpha`, `heads`
  circuit stats, `laser --scan`) come from the eigenvalues of the smaller Gram matrix
  (W Wᵀ or Wᵀ W) — that eigenvalue set *is* the ESD the power-law fit is defined on, and one
  symmetric eigendecomposition is several times cheaper than a full SVD. Operations that
  produce vectors and write weights (`lowrank`, `laser --apply`, `project-out --pca`) use the
  full SVD. `laser --scan` decomposes each matrix once and fits α of a rank-r truncation on
  the truncated spectrum `σ[:r]` (the truncation's exact singular values) instead of
  re-decomposing six reconstructed matrices.
- **NumPy at the boundaries only.** safetensors / npz / pt bytes, memmaps, `np.load` of
  vectors and activation files, patch `delta/*.npz` files (unchanged format, so existing
  `.wsp` patches apply), content hashing over host bytes, and the renderers (`heat`, `hist`,
  sparklines). Scalar-heavy bookkeeping also runs on host after the heavy linear algebra has
  been done in jnp: the CSN power-law fit's KS loop over xmin candidates, the `rank` energy
  curve, ordering of outlier channels / dormant units / super-weight candidates.
- **Randomness.** `noise`, `new --init normal`, `lora attach`, `reinit-dormant`,
  `merge --method dare`, `grow width` and `evolve merge` draw from `jax.random` with a key
  derived from `--seed` (fresh OS entropy when no seed is given). Results are deterministic
  for a given seed but differ from the NumPy generator the pre-JAX version used.
- **Metal (experimental, not installed).** `uv pip install -e ".[metal]"` adds Apple's
  `jax-metal` plugin, which places arrays on the GPU. It has no 64-bit float support, so the
  x64 flag is ineffective there and patch deltas lose their bit-exactness; it is not exercised
  by the tests. `JAX_PLATFORMS=cpu` forces the CPU backend back on when the plugin is present.

### Choices where the spec left room

- `commands/` package: the 89 commands are registered in `ws/commands/*.py` (one module per
  group) and `cli.py` / `shell.py` are thin front ends over that registry. Commands are
  argparse subparsers that raise instead of exiting, so the shell survives bad input.
- Tensors are an immutable pytree (`dict path → jax array`); every op in `ws/ops/` is a pure
  function (arrays in, new arrays out; jax arrays cannot be mutated, and region writes use
  `.at[idx].set`). The staged edit is an overlay of proposed full tensors on top of the
  committed overlay on top of the lazy store (tensors are read from disk and converted on
  first access, then cached). `commit` materialises the overlay diff into a patch;
  `undo`/`redo` apply patches backwards/forwards; snapshots are references to the immutable
  arrays, so they are cheap.
- The compute backend is JAX with 64-bit mode on (above); NumPy is used only where
  bytes enter or leave: file formats, hashing, rendering, and the scalar bookkeeping of the
  fits and rankings.
- `.weight` is preferred when a path names a module (`q_proj` → `q_proj.weight`); biases are
  addressed explicitly.
- `config set`, `loop`, `grow` and `quantize` metadata take effect in the session immediately
  and are recorded in the next `commit`'s patch (`config_changes`, `metadata_changes`), so
  `undo` restores them; `save` writes them.
- `patch apply` stages (it does not commit), so a replay is reviewed with `diff` and recorded
  with a rationale like any other edit. `patch export 1` also accepts a history number.
- Structural edits (`new`, `delete`, `resize`, `lora`, `grow`) are staged like writes; their
  patch entries are "replace" deltas holding the old and new arrays, so undo is exact.
- Quantisation is simple symmetric per-group (last axis) into an I8 tensor plus a float32
  `<name>.scales`; 4-bit uses the levels −7…7 inside int8. Metadata `weightshell.quant`
  records bits and group. Arithmetic on an I8 tensor is refused until `dequant`.
- `stats --by row|col` shows the first 32 rows by default (`-n`), `compare` the top 40.
- The spectrum fit is on the ESD (λ = σ², Martin & Mahoney convention), computed as the
  eigenvalues of the Gram matrix; the verdict bands are labelled as heuristics in the output.
  `laser --scan` ranks by the reduction of the distance of α to [2, 6] (weight-only), fitting
  each truncation on its exact truncated spectrum, so a keep fraction that leaves fewer than
  ten singular values reports "fit undetermined" rather than a number; use `check` for a
  runner-based ranking.
- `remove-direction` defaults to the output axis on square matrices when a `--dir` vector is
  given; `project-out` requires `--axis` there.
- `merge` accepts several models (ties/dare/stock/soup); `stock` needs at least two.
- `evolve merge` is a minimal (μ+λ) search: per-layer coefficient vectors, Gaussian mutation,
  fitness from a user command run on a temporary checkpoint.
- Piped input to `ws` (no TTY) is executed line by line like a script.
- History lives in `~/.ws_history` (`WS_HISTORY` overrides). Rich tables use the terminal width;
  when output is piped the console is 160 columns wide (or `COLUMNS`).
