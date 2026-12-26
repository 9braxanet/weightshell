<p align="center"><img src="banner.svg" alt="weightshell operator manual" width="100%"></p>

<details><summary>plain-text banner</summary>

```
┌───────────────────────────────────────────────────────────────────┐
│                                                                   │
│ █   █ █████ █████  ████ ▓   ▓ ▓▓▓▓▓  ▓▓▓▓ ▒   ▒ ▒▒▒▒▒ ░     ░     │
│ █   █ █       █   █     ▓   ▓   ▓   ▓     ▒   ▒ ▒     ░     ░     │
│ █ █ █ ████    █   █  ██ ▓▓▓▓▓   ▓    ▓▓▓  ▒▒▒▒▒ ▒▒▒▒  ░     ░     │
│ ██ ██ █       █   █   █ ▓   ▓   ▓       ▓ ▒   ▒ ▒     ░     ░     │
│ █   █ █████ █████  ████ ▓   ▓   ▓   ▓▓▓▓  ▒   ▒ ▒▒▒▒▒ ░░░░░ ░░░░░ │
│                                                                   │
│ █▇▇▇▆▆▆▅▅▅▅▄▄▄▄▃▃▃▃▃▂▂▂▂▂▁▁▁▁▁  (σ, largest → smallest)           │
│ address · verb · diff · commit · undo             operator manual │
│ ws[model]> _                                                      │
└───────────────────────────────────────────────────────────────────┘
```

</details>

weightshell lets you open a neural network checkpoint the way you would open a filesystem: look
around, pick a tensor or a slice of one, change it, see exactly what moved, and commit the change
as a patch you can undo, export and replay. The files on disk are never touched until you ask for a
save, and even then only into a new location.

The shell is built for one kind of person: an operator who wants to understand and reshape a model's
weights by hand, with evidence at every step, without writing a training script. If you have ever
wanted to ask "what does layer 12 actually look like?" or "what happens if I remove this direction?",
this is the tool for that conversation.

**How to use this manual.** Read §1 and §2 once; they take five minutes and everything else builds on
them. After that, jump to whatever you are trying to do. Every example is real output from the shell
on the small fixture model that ships in `fixtures/tiny-qwen`, so you can type along.

- [REFERENCE.md](REFERENCE.md) has the exact flags of every command, generated from `help`.
- [RECIPES.md](RECIPES.md) has paste-able procedures for common jobs.
- [../DESIGN.md](../DESIGN.md) is the specification, if you want to know why things are the way they are.

**Contents**

1. [Your first session](#1-your-first-session)
2. [Five ideas that explain everything](#2-five-ideas-that-explain-everything)
3. [Pointing at weights](#3-pointing-at-weights)
4. [Looking before you touch](#4-looking-before-you-touch)
5. [Changing weights safely](#5-changing-weights-safely)
6. [Undo, snapshots and patches that travel](#6-undo-snapshots-and-patches-that-travel)
7. [Letting the shell find the problems](#7-letting-the-shell-find-the-problems)
8. [Surgery](#8-surgery)
9. [Working with several models](#9-working-with-several-models)
10. [Running the model](#10-running-the-model)
11. [Recording and replaying](#11-recording-and-replaying)
12. [When something looks wrong](#12-when-something-looks-wrong)

---

## 1. Your first session

Launch the shell with a model:

```sh
ws -m fixtures/tiny-qwen
```

The prompt shows which model you are talking to:

```
ws[tiny-qwen]>
```

Now a complete session, start to finish. Look at a matrix, change part of it, inspect the change,
commit it.

```
ws[tiny-qwen]> rank layers.0.mlp.down_proj
model.layers.0.mlp.down_proj.weight  (64, 128): effective rank (entropy) = 59.21, stable rank = 23.91, rank at 99% energy = 60 of 64
  energy curve: 50%→16  80%→33  90%→43  95%→50  99%→60  99.9%→64
  ▁▁▁▁▂▂▂▂▃▃▃▃▃▄▄▄▄▄▅▅▅▅▅▅▅▅▆▆▆▆▆▆▆▆▆▆▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇█  (cumulative energy)

ws[tiny-qwen]> sel tail = layers.0.mlp.down_proj[:, 0:8]
@tail = layers.0.mlp.down_proj[:, 0:8]  (1 region: model.layers.0.mlp.down_proj.weight[:, 0:8])

ws[tiny-qwen]> scale @tail 0.5
staged: 512 elements (0.478%) in 1 tensor · ‖Δ‖₂ = 0.567 · use diff / commit

ws[tiny-qwen]> diff
tensor                                kind          shape   elements   of tensor     ‖Δ‖₂   ‖before‖   ‖after‖    max|Δ|
────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────
model.layers.0.mlp.down_proj.weight   changed   (64, 128)        512       6.25%   0.5674      4.515     4.406   0.07317
commands: scale @tail 0.5
staged: 512 elements (0.478%) in 1 tensor · ‖Δ‖₂ = 0.567 · use diff / commit

ws[tiny-qwen]> commit -m "halve the first 8 input columns of layer 0 down_proj"
committed a35ab2ea: 1 tensors, 512 elements (0.478% of weights), ‖Δ‖₂ = 0.5674  — halve the first 8 input columns of layer 0 down_proj

ws[tiny-qwen]> undo
undid a35ab2ea: 1 tensors, 512 elements restored  (halve the first 8 input columns of layer 0 down_proj)
```

That is the whole rhythm of the tool: **name a region, apply a verb, read the diff, commit, and know
you can take it back.** Everything in the rest of this manual is a variation on those five steps.

Other ways to start:

```sh
ws                                   # shell with no model; `load path/` when ready
ws -m model/ stats layers.3.mlp      # run one command, print, exit
ws -m base/ -m tuned/ compare base tuned --by layer    # open several; the first is current
ws script session.ws                 # replay a recorded session
```

Three commands will answer most questions you have while working: `help` lists every command by
group, `help <command>` shows one command's usage, and `explain <recipe>` tells you what a surgical
recipe does, which paper it comes from and when it helps. `quit` leaves.

A checkpoint is a directory with `config.json` and one or more `.safetensors` shards in the Hugging
Face layout, or a single `.safetensors`, `.npz` or `.pt` file (`.pt` needs the `torch` extra). Loading
is lazy, so opening a 70B model is instant; tensors are read when a command touches them.

---

## 2. Five ideas that explain everything

If you remember these five, you will never be surprised by the shell.

<p align="center"><img src="fig-loop.svg" alt="the loop every edit follows" width="100%"></p>

**1. Address, then verb.** Every command names *what* it works on first and *what to do* second:
`laser layers.12.mlp.down_proj --keep 0.5`. The address is tab-completable and is the thing you think
in. §3 covers every way to write one.

**2. Nothing is written until you commit.** Write commands do not change the model. They put a
proposed value in a *staging area*. `diff` shows what is staged, `commit -m "why"` makes it real,
`discard` throws it away. While something is staged, reads see the committed model with the staged
changes laid over it, so you can inspect the proposal before deciding.

**3. A commit is a patch.** Each commit stores only what changed, the model's hash before and after,
the commands that produced it, and your one-line reason. Patches can be undone, redone, exported to a
`.wsp` file, applied to another copy of the same model, and diffed against each other. Your edit
history is a stack of these, and because every delta is exact, `blame` can say which patches touched
a region and `bisect` can find the one that broke a metric (§6).

**4. Scans are free.** Every surgical recipe defaults to `--scan`, which reports what it *would* do
and the expected effect, and writes nothing. Add `--apply` to stage the edit. `doctor` runs every scan
at once and ranks the results, and `trace` finds where in the computation a behaviour lives (§7). You
can explore aggressively because exploring costs nothing.

**5. Prove it moved.** A number in a scan is a ranking heuristic, not a probability. The judge is
`check`, which runs a prompt set before and after your edit, alongside `compare` for how far the
weights went and `probe` for what the activations are doing. Make a habit of running `check` before
`commit` on anything that matters.

---

## 3. Pointing at weights

Addresses are short because the shell fills in the boring parts. `layers.15.mlp.down_proj` means
`model.layers.15.mlp.down_proj.weight`: the `model.` prefix and the `.weight` suffix are optional.
Only `.bias` has to be spelled out, since a module can have both.

| you type | you get |
|---|---|
| `layers.15.mlp.down_proj` | one tensor |
| `layers.15` or `layers.15.mlp` | every tensor beneath that module |
| `layers.*.self_attn.q_proj`, `layers.1[0-9].*` | a glob (fnmatch rules) |
| `layers.15.mlp.down_proj[:, 100:164]`, `embed_tokens[0:1000]` | a NumPy slice; spaces inside `[...]` are fine |
| `@heads`, `@neuron`, `@loopdir` | a saved selection (below) |
| `tuned:layers.3.mlp.down_proj` | a tensor in another open model, where a command accepts one |

When an address misses, the error tells you what exists instead of leaving you guessing:

```
layers.99 not found; layers.0–1 exist
```

### Saved selections

Some regions are worth naming. `sel name = <address>` saves one, `sel` alone lists them, and from
then on `@name` works anywhere an address does:

```
ws[base]> sel tail = layers.0.mlp.down_proj[:, 0:8]
ws[base]> info @tail
ws[base]> scale @tail 0.5
```

Two selections are built in because they are hard to write by hand. `select heads <layer> h=<n>`
resolves an attention head to its four slices, and it is GQA-aware: it reads `num_attention_heads`
and `num_key_value_heads` from `config.json`, so head 1 below correctly shares KV head 0 with head 0.

```
ws[base]> select heads layers.0 h=1
@heads
region                                                shape
model.layers.0.self_attn.q_proj.weight[16:32, :]   (16, 64)
model.layers.0.self_attn.k_proj.weight[0:16, :]    (16, 64)
model.layers.0.self_attn.v_proj.weight[0:16, :]    (16, 64)
model.layers.0.self_attn.o_proj.weight[:, 16:32]   (64, 16)
```

`select neuron <layer> i=<n>` does the same for one MLP unit: its `gate_proj` row, `up_proj` row and
`down_proj` column. Add `--as name` to either to choose the name.

A selection with several regions behaves like one object. `info @heads` prints one block per region,
`scale @heads 0.9` scales all four, and `transplant` moves all four at once.

---

## 4. Looking before you touch

Most of a good session is reading. These commands answer "what is in here?" at increasing depth:

| you want to know | command |
|---|---|
| what the model is made of | `tree [path] [--depth n]`: hierarchy with shapes, dtypes, parameter counts and % of total |
| the basics of one tensor | `info <sel>`: shape, dtype, where it lives on disk, min/max/mean/std, norm, zeros, NaN/Inf |
| a one-line summary per tensor, row or column | `stats <sel> [--by row\|col]`: norm, mean, std, kurtosis, sparsity |
| the biggest entries and where they are | `top <sel> [-n] [--by abs\|value\|rownorm\|colnorm]` |
| the shape of the distribution | `hist <sel>` for a histogram, `heat <sel>` for a colour heatmap of a downsampled slice |
| channels that stand out | `outliers <sel> [--k]`: magnitude above k× the median |
| whether a matrix is well trained | `spectrum <sel> --fit`: singular values plus the heavy-tail exponent α and a verdict |
| how much of a matrix is really there | `rank <sel>`: effective rank, stable rank, energy curve |
| how the attention heads compare | `heads <layer>`: per-head norms of Q, K, V, O and the QK / OV circuits |
| how far two models are apart | `compare <a> <b> [path] [--by layer]` |

Three of them in action on the fixture:

```
ws[base]> spectrum layers.0.mlp.down_proj --fit
model.layers.0.mlp.down_proj.weight  (64, 128)  64 singular values  σ₁ = 0.9234  σ_min = 0.169  cond = 5.462
  █▇▇▇▇▇▆▆▆▆▆▆▆▆▅▅▅▅▅▅▅▅▅▅▄▄▄▄▄▄▄▄▃▃▃▃▃▃▃▃▃▃▃▂▂▂▂▂▂▂▂▁▁▁▁▁▁▁▁▁  (σ, largest → smallest)
  ESD power-law tail (CSN MLE, KS-minimised xmin): α = 6.742 ± 1.658  xmin = 0.5702  tail n = 12/64  KS = 0.1096
  verdict: under-trained — α > 6: under-trained / random-like tail (heuristic)

ws[base]> rank layers.0.mlp.down_proj
model.layers.0.mlp.down_proj.weight  (64, 128): effective rank (entropy) = 59.21, stable rank = 23.91, rank at 99% energy = 60 of 64
  energy curve: 50%→16  80%→33  90%→43  95%→50  99%→60  99.9%→64

ws[base]> heads layers.0
layers.0: 4 heads × 16 (2 KV heads, hidden 64)
head   kv     ‖Q‖     ‖K‖     ‖V‖     ‖O‖     ‖QK‖     ‖OV‖
   0    0   1.614   1.572   1.518   1.549   0.6351   0.5904
   1    0   1.603   1.572   1.518   1.574   0.6289   0.5947
   ...
```

**How to read α.** The exponent describes the tail of the singular value spectrum. A trained matrix
usually lands between 2 and 6. Below 2 suggests the matrix has over-correlated and is leaning on a
few directions. Above 6 means the tail looks random, as in an untrained matrix or pure noise. The
fixture's weights are random, so 6.7 is exactly right, and the verdict line says so.

---

## 5. Changing weights safely

Write commands take an address and stage a new value. None of them touch the model until you commit.

| you want to | command |
|---|---|
| assign a value or a formula | `set <sel> <value\|expr>`, where the expression sees the tensor as `x`: `x * 2`, `np.clip(x, -1, 1)` |
| do arithmetic | `scale <sel> k`, `add <sel> k`, `zero <sel>`, `clip <sel> lo hi` |
| add another region of the same shape | `add <sel> @other` or `add <sel> other.tensor[...]` |
| perturb reproducibly | `noise <sel> --std s [--seed n]` |
| keep only the strongest directions | `lowrank <sel> k` for the best rank-k approximation |
| remove one direction | `project-out <sel> --dir <spec> [--axis in\|out]` |
| copy from another model or another place | `graft <model:sel> <dst>`, with `--allow-resize` if the shapes differ |
| shrink to int8 and back | `quantize <sel>` writes a `.scales` tensor beside it; `dequant <sel>` restores |

Several writes accumulate into one staged edit. Each tensor keeps only its latest staged value, and
the staged edit remembers every command that built it:

```
ws[base]> scale @tail 0.5
staged: 512 elements (0.478%) in 1 tensor · ‖Δ‖₂ = 0.502 · use diff / commit
ws[base]> noise layers.0.mlp.up_proj --std 0.01 --seed 1
staged: 8,704 elements (8.13%) in 2 tensors · ‖Δ‖₂ = 1.02 · use diff / commit
ws[base]> diff
tensor                                kind          shape   elements   of tensor     ‖Δ‖₂   ‖before‖   ‖after‖    max|Δ|
model.layers.0.mlp.down_proj.weight   changed   (64, 128)        512       6.25%    0.502      4.014     3.919   0.06605
model.layers.0.mlp.up_proj.weight     changed   (128, 64)      8,192        100%   0.8921      4.582     4.665   0.03829
commands: scale @tail 0.5; noise layers.0.mlp.up_proj --std 0.01 --seed 1
ws[base]> commit -m "demo edit"
committed 3b1f…: 2 tensors, 8,704 elements (8.13% of weights), ‖Δ‖₂ = 1.02  — demo edit
```

> [!TIP]
> Not happy with it? `discard` empties the staging area and nothing happened. Nothing reaches disk
> until you `save`, and `save` never writes over the files it has open.

The `diff` table is worth learning to read quickly. *elements* and *of tensor* tell you how much of
each tensor you touched. *‖before‖* against *‖after‖* tells you whether you grew or shrank it. *max|Δ|*
catches the single largest jump, which is where a bad edit usually shows itself first.

A command that leaves a tensor exactly as it was stages nothing for that tensor. This matters for
whole-model operations: `merge` or `task-vector apply` across all 27 tensors of the fixture lists only
the 7 that actually move.

### Protecting what must not change

`pin <sel>` guards weights against later edits. A command that would change a pinned region is refused:

```
… is pinned (protected); the edit would change it — use --force to override
```

`pin --list` shows your pins and `pin --unpin <sel>` removes one. The classic use: pin the
super-weights and the embeddings, then sweep an aggressive recipe over everything else without worrying.
When you would rather let the data choose, `importance --method fisher` scores every weight on a
prompt set and `pin --importance --top-frac 0.01` pins the top one percent (§7).

### Writing to disk

Committing and saving are separate on purpose. Commit as often as you like inside the session.
When you want a checkpoint other tools can load, `save path/` writes the committed state to a new
directory, and `save path/ --patched-only` writes just the tensors that changed. The shell refuses to
save over the checkpoint it has open, so the original is always there to go back to.

---

## 6. Undo, snapshots and patches that travel

<p align="center"><img src="fig-staging.svg" alt="checkpoint, patches and the staged overlay" width="100%"></p>

Every commit lands on a history you can walk:

```
ws[base]> history            # committed patches with id, size, rationale; shows the undo/redo position
ws[base]> undo               # revert the last patch (it moves to the redo list)
ws[base]> redo
ws[base]> snapshot after-laser
ws[base]> rollback after-laser    # return to that state (patches after it are undone)
ws[base]> snapshots
```

Use `snapshot` the way you would use a named bookmark: before trying something risky, so `rollback`
gets you back in one word regardless of how many commits came after.

### Patches leave the session

A patch is more than an undo entry. It is a self-contained description of an edit that can be
exported, inspected, and applied somewhere else:

```
ws[base]> patches
id         created                     tensors   elements   fraction    ‖Δ‖₂   rationale
74d1efa7   2026-12-17T07:43:24+00:00         7     53,248      49.7%   2.231   linear merge 0.5 with tuned
ws[base]> patch export 1 merge.wsp              # by history number or id; a directory or a .wsp zip
ws[base]> patch show merge.wsp                  # metadata, hashes, commands, per-tensor table
ws[base]> patch apply merge.wsp --dry-run
patch 74d1efa7: 7 tensors; model hash matches the patch's model_hash_before
  overlap: 7/7 tensors (100%)
  dry run: nothing staged
ws[base]> patch apply merge.wsp                 # stages it; commit to apply
ws[base]> patch diff a.wsp b.wsp
```

Inside a `.wsp` you will find `patch.json` and a `delta/` folder of `.npz` files. The JSON carries the
patch id, when it was made, the model hash before and after, your rationale, the commands that
produced it, and stats including `fraction`, the share of all parameters it touches. The deltas are
stored exactly, so exporting a patch and applying it to a fresh copy of the same checkpoint
reproduces the edited model bit for bit.

Applying to a *different* checkpoint is checked first. Every tensor's presence and shape is verified,
the overlap is reported, and nothing is staged unless all of them match. The model-hash line tells
you plainly whether you are standing on the base the patch was made for.


### Who touched what, and what broke

Every patch stores exact per-element deltas, so provenance is a lookup. `blame <sel>` lists the
patches that changed a region; `bisect` binary-searches the history for the first patch that made
a metric worse. Here a session made four edits, one of which multiplied both output projections by
40:

```
ws[tiny-qwen]> bisect --set p.txt --runner jax
bisect  threshold 5.563 (lower is better)
state               model   score   verdict
    0            original   5.539   good
    2   after #2 8ccb61c1   5.538   good
    3   after #3 de908d29   5.587   bad
    4   after #4 5801e5cf   5.587   bad
first bad patch: #3 de908d29  — scale o_proj (oops)
  commands: set 'layers.*.self_attn.o_proj' 'x * 40'
  4 evaluations for 4 patches · `patch show de908d29` · `blame <sel>` to see what else touched its tensors
ws[tiny-qwen]> blame layers.0.self_attn.o_proj
blame model.layers.0.self_attn.o_proj.weight  (4,096 weights)
#      patch   elements in region   ‖Δ‖ in region   delta   rationale             first command
3   de908d29                4,096           123.7   dense   scale o_proj (oops)   set 'layers.*.self_attn.o_proj' 'x * 40'
  1 of 4 patches touched it · last: #3 de908d29 · `patch show de908d29` for the full record
```

`bisect` scores each probed state with the mean loss on a prompt set (`--set`, lower is better) or
with any shell command that prints a number (`--metric "python score.py"`, the checkpoint path is
appended). It reverts the later patches temporarily and puts everything back afterwards. Four
patches took four evaluations here; forty would take about seven.

---

## 7. Letting the shell find the problems

You do not have to know where to look. `doctor` runs every scan, ranks what it finds, and writes nothing:

```
ws[base]> doctor
doctor base  27 tensors, 107,072 params  ·  weight-only (add --prompts/--acts for activation scans)
#   site                     finding                                recipe   expected effect                              conf
1   layers.0 mlp.down_proj   1 matrices with α > 6 (under-trained   alpha    no edit; these matrices look untrained —     0.35
                             / random-like tail; max α = 6.74)               more data or merging from a trained sibling
confidence is a heuristic ranking, not a probability · `explain <recipe>` for the method · nothing was written
```

Each row names a site, what was found, the recipe that addresses it, and what that recipe is expected
to do. The *conf* column ranks the rows against each other and nothing more. On the random fixture,
doctor correctly reports that the matrices look untrained and that no edit will help. That honesty is
the feature: it would rather say "nothing to gain" than invent an opportunity.

Scans come in two kinds:

- **Weight-only scans** need nothing but the checkpoint: `alpha` (heavy-tail exponent per matrix),
  `super-weights` (the handful of entries early `down_proj` matrices depend on), `laser --scan`,
  `spectrum --fit`.
- **Activation scans** need a prompt file and a runner (§10): `dormant --prompts f` finds MLP units
  that never fire, `massive --prompts f` finds massive activations and attention sinks, and
  `directions <layer> --contrast a.txt b.txt` computes the difference-of-means direction between two
  prompt sets at a layer and reports which matrices write it. Add `--save v.npy` to keep that direction
  for `remove-direction`.

> [!NOTE]
> Before you apply any recipe for the first time, run `explain <recipe>`. It prints what the recipe
> does, the heuristic it rests on, the paper it comes from, when it helps and when it does not. It is
> the shell's way of making sure you know what you are about to do to the model.


### Finding where a behaviour lives

`doctor` looks at the weights. `trace` looks at the computation. It runs a prompt clean, corrupts
part of it, then restores one activation at a time and measures how much of the answer comes back.
The cells that recover most become the `@trace` selection, so the next command can edit exactly
those matrices:

```
ws[tiny-qwen]> trace "the cat sat on the" --what resid,mlp
trace 'the cat sat on the' → 'y'  p(clean) 0.011  p(corrupt) 0.007  · noise σ = 3× embedding std on tokens 0–16
    pass   resid @ span   resid @ last   mlp @ span   mlp @ last
layers.0          +0.99          -0.23        +0.21        -0.68
layers.1          +0.00          +1.00        +0.00        -0.67
@trace = model.layers.1.self_attn.o_proj.weight, model.layers.1.mlp.down_proj.weight, model.layers.0.self_attn.o_proj.weight,
model.layers.0.mlp.down_proj.weight  (best: resid layers.1 @ last, recovery +1.00)
recovery = (p_patched − p_corrupt) / (p_clean − p_corrupt) · basis: Meng et al. 2022 (ROME causal tracing) — arXiv:2202.05262; …
```

A recovery of +1.00 means restoring that activation brings the clean prediction back completely.
`--heads layers.L` ranks the individual heads of one layer, `--positions all` draws recovery per
token as a sparkline, and `--against "<prompt2>"` swaps a minimal-pair prompt in instead of noise,
which is the sharper tool when you have one.

`importance` scores every weight from a prompt set. `--method wanda` is weight magnitude times the
norm of the input feature it reads, a forward pass only. `--method fisher` is the squared gradient
of the next-token loss, a backward pass through JAX. The scores stay in the session and feed two
verbs: `pin --importance --top-frac 0.01` protects the most important weights before a LASER,
quantise or merge, and `merge <models> --method fisher` averages models by what each one knows.
On the fixture, 0.1 % of the weights by Fisher score sit in the embeddings, the unembedding and the
value projections, which is what you would expect of a model that has learned little beyond token
statistics.

---

## 8. Surgery

Recipes are the structured edits: operations with a theory behind them, a scan that predicts their
effect, and a paper you can read. All of them share three flags. `--scan` (the default) reports,
`--apply` stages, `--force` overrides pins. `trace` (§7) tells you where to aim them.

| recipe | what it does | where it usually pays off |
|---|---|---|
| `laser [sel] [--layers a:b --types t] --keep f` | replaces matrices by their rank-(f·min(shape)) approximation; `--scan` sweeps layers × keep fractions and ranks by how far α moves toward the healthy band | late MLP down projections |
| `remove-direction <sel> --dir <spec> [--axis in\|out]` | orthogonalises matrices against a direction so they can no longer write it (out) or read it (in) | refusal ablation, loop fixes |
| `reinit-dormant --prompts f [--tau]` | re-initialises dormant units' input weights and zeroes their output weights, which preserves function at that moment | plasticity recovery |
| `rank-one-edit <layer> --key @k --value @v` | ROME-style rank-one update of an MLP down projection so that key maps to value | fact editing |
| `transplant src-model:layers.L.H layers.L.H` | copies one attention head between models of the same geometry | borrowing a circuit |
| `line-scale [--task-vector name] --start a --end b` | scales the staged edit or a task vector linearly with depth | keeping shallow layers near the base |
| `pin <sel>` | protects weights from later edits | super-weights, embeddings |
| `bake-direction <sel> --dir <spec> --coef c` | compiles a steering vector into the weights: adds c·v̂ to the matrix's output through its bias, or as a rank-one update on the mean input when there is no bias | persisting a `directions` vector without a runtime hook |

Here is a LASER pass from scan to commit, showing why you scan first:

```
ws[base]> laser --scan
laser scan: 2 matrices × 6 keep fractions, ranked by movement of α towards [2, 6]
tensor                                keep    rank   α before   α after   energy kept   score   why
model.layers.0.mlp.down_proj.weight    0.5   64→32      6.742     6.742         79.1%       0   no movement; α stays outside the band — nothing to gain here
...
ws[base]> laser layers.0.mlp.down_proj --keep 0.5 --apply
laser  model.layers.0.mlp.down_proj.weight  keep=0.5   (rank 64→32)
  before  α=6.742  ‖W‖=4.515   after  α=6.742  ‖W‖=4.014   energy kept 79.1% … 100% of entries touched
  basis   Sharma et al. 2023 — reducing high-order components of late MLP matrices can improve reasoning
  staged: 8,192 elements (7.65%) in 1 tensor · ‖Δ‖₂ = 2.07 · use diff / commit
  staged · diff / commit -m "…" / discard
ws[base]> check --set prompts.txt          # does it help? (needs a runner)
ws[base]> commit -m "laser 0.5 on layer 0 down_proj"
```

The scan told us, in words, that this matrix has nothing to gain. On a trained model the *why*
column would instead say how far α moved and the *score* would rank the candidates. Either way the
pattern is the same: scan, pick a target, apply, `check`, and only then commit.

---

## 9. Working with several models

<p align="center"><img src="fig-models.svg" alt="several models open, edits land on the current one" width="100%"></p>

Open as many models as you need. One of them is *current*, and that is the one your edits land on.

```
ws[base]> load tuned/ --as tuned        # load makes the new model current …
ws[tuned]> use base                     # … so switch back if you want to edit the base
ws[base]> models
name      format        tensors    params   patches   staged   path
  base    safetensors        27   107,072         0        -   …/base
* tuned   safetensors        27   107,072         0        -   …/tuned
ws[base]> compare base tuned --by layer
base → tuned  (5 layers)
       layer   rel Δ‖·‖_F   cosine   changed    ‖Δ‖₂   note
    layers.1       0.2127   0.9822     77.2%   3.157
    layers.0       0.2121   0.9823     66.2%   3.152
     lm_head            0        1        0%       0
ws[base]> compare base tuned layers.1           # one module, per tensor
```

> [!WARNING]
> **`load` switches to the model it just loaded.** Load a donor and merge straight away and you are
> merging the donor into itself: the shell stages 0 elements and `commit` reports `nothing staged`.
> Run `use base` first.
> The prompt always shows where you are.

### Moving capabilities around

A *task vector* is the difference between a fine-tuned model and its base: θ_tuned − θ_base. It
captures what the fine-tune learned as a direction in weight space you can scale, subtract, or add to
a different model. Task vectors and merges act on the current model, using the others as sources:

```
ws[base]> task-vector make base tuned --name ft
task vector 'ft': 27 tensors, ‖τ‖₂ = 4.461, 49.7% of entries non-zero  (held in the session on base; apply with `task-vector apply ft --scale k`)
ws[base]> task-vector apply ft --scale 0.5       # θ + 0.5τ, staged; negative scale subtracts the capability
ws[base]> line-scale --task-vector ft --start 0 --end 1 --apply   # shallow layers 0×, deep layers 1×
ws[base]> merge tuned --method ties --density 0.5 --scan          # sign conflicts and norms, nothing staged
ws[base]> merge tuned --method linear --weight 0.5                # also: ties, dare, stock, soup, fisher; all but linear take several models
ws[base]> extrapolate base tuned --alpha 0.5 --scan               # ExPO: θ_tuned + α(θ_tuned − θ_base)
ws[base]> transplant tuned:layers.1.0 layers.1.0 --scan            # head 0 of layer 1, from tuned into base
ws[base]> graft tuned:layers.1.mlp.down_proj[:, 0:64] layers.1.mlp.down_proj[:, 0:64]
```

`extrapolate` deserves a word. Instead of stopping at the fine-tuned weights, it keeps going in the
same direction by a factor α, on the bet that the fine-tune was heading somewhere good and did not
get all the way there. Scan it first; it can overshoot.

### Changing the shape of the model

- `grow depth --copy a:b --at c` duplicates a block of layers and updates `num_hidden_layers`, the
  depth up-scaling trick behind several "frankenmerge" models.
- `grow width <sel> --to n` widens MLPs while preserving the function they compute.
- `loop a:b --k n` records a repeat-block spec in the checkpoint metadata; `loop --clear` removes it.
  The built-in jax runner runs the block n times, and `probe` then labels its rows per pass
  (`layers.12 (pass 2/2)`). The mlx and torch runners refuse to load a looped model rather than
  silently ignore the spec. Metadata survives `save` to safetensors or a directory, not to .npz or .pt.
- `lora attach`, `lora merge` and `lora detach` add, fold in, or remove low-rank factors.
- `new`, `delete`, `resize` and `config set` edit the structure directly when you know what you want.

---

## 10. Running the model

Some commands need a forward pass: `run`, `probe`, `check`, `dormant`, `massive`, `directions` with
prompt files, and `heads --score`. They use a *runner*, and `runners` shows which are available:

```
ws[base]> runners
runner          status                  how to enable
   mlx       available
 torch   not installed   uv pip install -e '.[torch]'
   jax       available
```

The shell tries mlx, then torch, then its built-in JAX runner, or you pick with `--runner jax|mlx|torch`.
The JAX runner is a jitted Llama/Qwen2-style forward pass meant for small models and tests. mlx and
torch handle real models and need `tokenizer.json` next to the checkpoint. On Apple silicon with a
0.5B model or larger, use mlx.

```
ws[base]> run "The capital of France is" --max-tokens 8
ws[base]> probe "The capital of France is" --what act|attn|logitlens [--layers a:b]
ws[base]> check --set prompts.txt [--before snapshot]
check
                  metric   before (same (no patch))   after (current)
                 prompts                          2                 2
  mean loss (nats/token)                      5.542             5.542
accuracy (answer prefix)                          -                 -
```

> [!IMPORTANT]
> `check` is the judge from idea 5 in §2. Scan numbers rank; `check` decides.

`check` takes one prompt per line, or JSONL records of the form
`{prompt, answer}` to also score accuracy. By default it compares the current model with the state
before the last patch. `--before <snapshot>` compares against a bookmark instead.

---

## 11. Recording and replaying

Anything you can do by hand you can do as a script, because the shell and the CLI share one parser:

```
ws[base]> record session.ws        # append every subsequent command to a file
...
ws[base]> stop
ws[base]> script session.ws        # replay (one command per line, # comments)
```

Or from the command line, `ws -m model/ script session.ws`. A recorded session is a complete,
reproducible description of an edit, and the committed patch records the same commands. Between the
two, you can always answer "what exactly did we do to this model?"

---

## 12. When something looks wrong

- **Tables print one word per line.** The pane is narrower than 100 columns, so each row renders as
  a labelled block. Widen the terminal to get the grid back.
- **`… is pinned (protected)`.** Your selection includes something you pinned. Narrow the selection,
  or add `--force` if you mean it.
- **`staged: 0 elements` and then `nothing staged`.** The operation left every element as it was. The usual cause is
  merging a model with itself: run `models` to see which is current, and remember `load` switches to
  the model it loaded.
- **`patch apply` reports a hash mismatch.** The patch was made on a different base. The overlap
  line says which tensors match, and nothing is staged unless all do.
- **`run` or `check` say no runner can load the model.** The message says how to enable one. The
  built-in JAX runner covers Llama/Qwen2-style checkpoints only.
- **`this command needs the built-in jax runner`.** `trace`, `importance` and `bake-direction`
  patch or differentiate the forward pass, which only the JAX runner exposes. Add `--runner jax`.
- **`fisher merge needs an importance scan of every model`.** Run `use <model>` then
  `importance --method fisher` (or wanda) for each model, with the same prompt file, then merge.
- **`the metric does not separate the states`.** `bisect` scored the first and last state the
  same way. Use a prompt set the edits actually affect, or pass `--threshold`.
- **`the mlx runner ignores weightshell.loop`.** A loop spec is set and that runner would run the
  un-looped model. Use `--runner jax`, or `loop --clear`.
- **`laser --scan` shows `nan` or "fit undetermined".** Fewer than ten singular values survive at
  that keep fraction, so the tail exponent cannot be fitted. Not an error.
- **`refusing to overwrite the loaded checkpoint`.** `save` never writes over the files it has open.
  Give it a new path.
- **The first command on a big tensor is slow.** JAX compiles the operation once per shape. The
  second call is fast.
