# weightshell command reference

Generated from `ws help` and `ws help <command>` by `docs/gen_reference.py`; do not edit by hand.
Conventions: `<sel>` is any address (path, glob, slice, `@name`), see the manual §3. Commands marked
*scan/apply* write nothing unless `--apply` is given. `--force` overrides `pin`.


## Contents

- **session**: [`blame`](#blame), [`bisect`](#bisect), [`load`](#load), [`models`](#models), [`use`](#use), [`save`](#save), [`snapshot`](#snapshot), [`rollback`](#rollback), [`snapshots`](#snapshots), [`history`](#history), [`undo`](#undo), [`redo`](#redo), [`script`](#script), [`record`](#record), [`stop`](#stop), [`help`](#help), [`quit`](#quit), [`sel`](#sel), [`select heads`](#select-heads), [`select neuron`](#select-neuron)
- **read**: [`tree`](#tree), [`info`](#info), [`stats`](#stats), [`top`](#top), [`hist`](#hist), [`heat`](#heat), [`outliers`](#outliers), [`spectrum`](#spectrum), [`rank`](#rank), [`heads`](#heads), [`compare`](#compare), [`diff`](#diff), [`patches`](#patches), [`patch show`](#patch-show), [`patch export`](#patch-export), [`patch diff`](#patch-diff)
- **write**: [`set`](#set), [`scale`](#scale), [`add`](#add), [`zero`](#zero), [`noise`](#noise), [`clip`](#clip), [`project-out`](#project-out), [`lowrank`](#lowrank), [`graft`](#graft), [`merge`](#merge), [`quantize`](#quantize), [`dequant`](#dequant), [`commit`](#commit), [`discard`](#discard), [`patch apply`](#patch-apply)
- **engineer**: [`new`](#new), [`delete`](#delete), [`resize`](#resize), [`lora attach`](#lora-attach), [`lora merge`](#lora-merge), [`lora detach`](#lora-detach), [`loop`](#loop), [`config show`](#config-show), [`config set`](#config-set)
- **check**: [`runners`](#runners), [`run`](#run), [`probe`](#probe), [`check`](#check)
- **diagnose**: [`doctor`](#doctor), [`super-weights`](#super-weights), [`alpha`](#alpha), [`dormant`](#dormant), [`directions`](#directions), [`massive`](#massive), [`explain`](#explain), [`importance`](#importance), [`trace`](#trace)
- **surgery**: [`remove-direction`](#remove-direction), [`laser`](#laser), [`reinit-dormant`](#reinit-dormant), [`transplant`](#transplant), [`rank-one-edit`](#rank-one-edit), [`line-scale`](#line-scale), [`bake-direction`](#bake-direction), [`pin`](#pin)
- **extrapolate**: [`task-vector make`](#task-vector-make), [`task-vector apply`](#task-vector-apply), [`task-vector list`](#task-vector-list), [`extrapolate`](#extrapolate), [`grow depth`](#grow-depth), [`grow width`](#grow-width), [`evolve merge`](#evolve-merge)

## session


### blame

which committed patches touched a region, how much, and why

```text
usage: blame [-h] sel

which committed patches touched a region, how much, and why

positional arguments:
  sel

options:
  -h, --help  show this help message and exit
```


### bisect

binary-search the patch history for the first patch that broke a metric

```text
usage: bisect [-h] [--metric METRIC] [--set PROMPT_SET] [--good GOOD]
              [--bad BAD] [--threshold THRESHOLD] [--lower-is-better]
              [--max-tokens MAX_TOKENS] [--runner {jax,numpy,mlx,torch}]

binary-search the patch history for the first patch that broke a metric

options:
  -h, --help            show this help message and exit
  --metric METRIC       shell command; the checkpoint path of each state is
                        appended; last number on stdout is the score
  --set PROMPT_SET      instead of --metric: prompt file scored by mean loss
                        with a runner (lower is better)
  --good GOOD           state known good (0 = before any patch, n = after
                        patch #n)
  --bad BAD             state known bad (default: the current state)
  --threshold THRESHOLD
                        score at or past which a state counts as bad (default:
                        midpoint of the good and bad scores)
  --lower-is-better     for --metric: smaller scores are better
  --max-tokens MAX_TOKENS
  --runner {jax,numpy,mlx,torch}
                        which runner to use (default: mlx, torch, then the
                        built-in jax runner; numpy is an alias for jax)
```


### load

open a checkpoint (lazy); several models can be open, one is current

```text
usage: load [-h] [--as NAME] path

open a checkpoint (lazy); several models can be open, one is current

positional arguments:
  path

options:
  -h, --help  show this help message and exit
  --as NAME   name to refer to the model by
```


### models

list open models

```text
usage: models [-h]

list open models

options:
  -h, --help  show this help message and exit
```


### use

switch the current model

```text
usage: use [-h] name

switch the current model

positional arguments:
  name

options:
  -h, --help  show this help message and exit
```


### save

write current state (original + committed patches) as a new checkpoint

```text
usage: save [-h] [--patched-only] [--shard-size SHARD_SIZE] path

write current state (original + committed patches) as a new checkpoint

positional arguments:
  path

options:
  -h, --help            show this help message and exit
  --patched-only        write only tensors touched by committed patches
  --shard-size SHARD_SIZE
                        split safetensors shards at this size, e.g. 2GB
```


### snapshot

name the current state of the model

```text
usage: snapshot [-h] name

name the current state of the model

positional arguments:
  name

options:
  -h, --help  show this help message and exit
```


### rollback

return the model to a named snapshot

```text
usage: rollback [-h] name

return the model to a named snapshot

positional arguments:
  name

options:
  -h, --help  show this help message and exit
```


### snapshots

list snapshots of the current model

```text
usage: snapshots [-h]

list snapshots of the current model

options:
  -h, --help  show this help message and exit
```


### history

edit history (committed patches, undo/redo state)

```text
usage: history [-h]

edit history (committed patches, undo/redo state)

options:
  -h, --help  show this help message and exit
```


### undo

undo the last committed patch

```text
usage: undo [-h]

undo the last committed patch

options:
  -h, --help  show this help message and exit
```


### redo

re-apply the last undone patch

```text
usage: redo [-h]

re-apply the last undone patch

options:
  -h, --help  show this help message and exit
```


### script

run a command file (one command per line; # comments)

```text
usage: script [-h] [--stop-on-error] file

run a command file (one command per line; # comments)

positional arguments:
  file

options:
  -h, --help       show this help message and exit
  --stop-on-error
```


### record

append every subsequent command to a file (until `stop`)

```text
usage: record [-h] file

append every subsequent command to a file (until `stop`)

positional arguments:
  file

options:
  -h, --help  show this help message and exit
```


### stop

stop recording

```text
usage: stop [-h]

stop recording

options:
  -h, --help  show this help message and exit
```


### help

list commands, or show one command's usage

```text
usage: help [-h] [cmd ...]

list commands, or show one command's usage

positional arguments:
  cmd

options:
  -h, --help  show this help message and exit
```


### quit

exit the shell

```text
usage: quit [-h]

exit the shell

options:
  -h, --help  show this help message and exit
```


### sel

save a selection: sel name = <sel>; `sel` alone lists saved selections

```text
usage: sel [-h] [spec ...]

save a selection: sel name = <sel>; `sel` alone lists saved selections

positional arguments:
  spec

options:
  -h, --help  show this help message and exit
```


### select heads

resolve one attention head to its q/k/v/o slices (saved as @heads)

```text
usage: select heads [-h] [--as NAME] layer h

resolve one attention head to its q/k/v/o slices (saved as @heads)

positional arguments:
  layer
  h           h=<n>

options:
  -h, --help  show this help message and exit
  --as NAME
```


### select neuron

resolve one MLP unit to its gate/up rows and down column (saved as @neuron)

```text
usage: select neuron [-h] [--as NAME] layer i

resolve one MLP unit to its gate/up rows and down column (saved as @neuron)

positional arguments:
  layer
  i           i=<n>

options:
  -h, --help  show this help message and exit
  --as NAME
```


## read


### tree

module hierarchy with shapes, dtype, parameter counts, % of total

```text
usage: tree [-h] [--depth DEPTH] [path]

module hierarchy with shapes, dtype, parameter counts, % of total

positional arguments:
  path

options:
  -h, --help     show this help message and exit
  --depth DEPTH
```


### info

shape, dtype, storage, min/max/mean/std, norm, zeros, NaN/Inf count

```text
usage: info [-h] sel

shape, dtype, storage, min/max/mean/std, norm, zeros, NaN/Inf count

positional arguments:
  sel

options:
  -h, --help  show this help message and exit
```


### stats

per-tensor or per-row/column table: norm, mean, std, kurtosis, sparsity

```text
usage: stats [-h] [--by {row,col}] [-n N] sel

per-tensor or per-row/column table: norm, mean, std, kurtosis, sparsity

positional arguments:
  sel

options:
  -h, --help      show this help message and exit
  --by {row,col}
  -n N            rows to show with --by
```


### top

largest entries or rows/columns with indices

```text
usage: top [-h] [-n N] [--by {abs,value,rownorm,colnorm}] sel

largest entries or rows/columns with indices

positional arguments:
  sel

options:
  -h, --help            show this help message and exit
  -n N
  --by {abs,value,rownorm,colnorm}
```


### hist

terminal histogram

```text
usage: hist [-h] [--bins BINS] [--log] sel

terminal histogram

positional arguments:
  sel

options:
  -h, --help   show this help message and exit
  --bins BINS
  --log
```


### heat

terminal heatmap of a (downsampled) slice, colour-scaled, with axis indices

```text
usage: heat [-h] [--rows ROWS] [--cols COLS] [--abs] sel

terminal heatmap of a (downsampled) slice, colour-scaled, with axis indices

positional arguments:
  sel

options:
  -h, --help   show this help message and exit
  --rows ROWS
  --cols COLS
  --abs
```


### outliers

channels whose magnitude exceeds k× the median (salient-channel candidates)

```text
usage: outliers [-h] [--k K] [--axis {row,col}] sel

channels whose magnitude exceeds k× the median (salient-channel candidates)

positional arguments:
  sel

options:
  -h, --help        show this help message and exit
  --k K
  --axis {row,col}
```


### spectrum

singular values; --fit adds the ESD power-law exponent α and a verdict band

```text
usage: spectrum [-h] [--fit] [-n N] sel

singular values; --fit adds the ESD power-law exponent α and a verdict band

positional arguments:
  sel

options:
  -h, --help  show this help message and exit
  --fit
  -n N        singular values to list
```


### rank

effective rank and energy curve

```text
usage: rank [-h] [--energy ENERGY] sel

effective rank and energy curve

positional arguments:
  sel

options:
  -h, --help       show this help message and exit
  --energy ENERGY
```


### heads

per-head norms of Q, K, V, O and the QK / OV circuit norms

```text
usage: heads [-h] [--head HEAD] [--qk] [--ov] [--score {induction,copy,prev}]
             layer

per-head norms of Q, K, V, O and the QK / OV circuit norms

positional arguments:
  layer

options:
  -h, --help            show this help message and exit
  --head HEAD
  --qk
  --ov
  --score {induction,copy,prev}
                        behavioural score on synthetic sequences (needs a
                        runner)
```


### compare

relative Frobenius change, cosine, changed-fraction per tensor or per layer; sorted

```text
usage: compare [-h] [--by {tensor,layer}] [-n N] a b [path]

relative Frobenius change, cosine, changed-fraction per tensor or per layer;
sorted

positional arguments:
  a
  b
  path

options:
  -h, --help           show this help message and exit
  --by {tensor,layer}
  -n N
```


### diff

the staged (uncommitted) edit, as a change summary

```text
usage: diff [-h]

the staged (uncommitted) edit, as a change summary

options:
  -h, --help  show this help message and exit
```


### patches

list committed patches

```text
usage: patches [-h]

list committed patches

options:
  -h, --help  show this help message and exit
```


### patch show

show one committed patch by id or history number (or a patch file)

```text
usage: patch show [-h] id

show one committed patch by id or history number (or a patch file)

positional arguments:
  id

options:
  -h, --help  show this help message and exit
```


### patch export

write a committed patch to a directory or .wsp zip

```text
usage: patch export [-h] id file

write a committed patch to a directory or .wsp zip

positional arguments:
  id
  file

options:
  -h, --help  show this help message and exit
```


### patch diff

compare two patches (ids or files)

```text
usage: patch diff [-h] a b

compare two patches (ids or files)

positional arguments:
  a
  b

options:
  -h, --help  show this help message and exit
```


## write


### set

assign a constant or an expression over `x` (e.g. `x * 2`, `np.clip(x, -1, 1)`)

```text
usage: set [-h] [--force] sel value

assign a constant or an expression over `x` (e.g. `x * 2`, `np.clip(x, -1,
1)`)

positional arguments:
  sel
  value

options:
  -h, --help  show this help message and exit
  --force     edit pinned weights anyway
```


### scale

multiply by k

```text
usage: scale [-h] [--force] sel k

multiply by k

positional arguments:
  sel
  k

options:
  -h, --help  show this help message and exit
  --force     edit pinned weights anyway
```


### add

add a constant, or a tensor region (`add <sel> @tensor` / `add <sel> other.tensor[...]`)

```text
usage: add [-h] [--force] sel value

add a constant, or a tensor region (`add <sel> @tensor` / `add <sel>
other.tensor[...]`)

positional arguments:
  sel
  value

options:
  -h, --help  show this help message and exit
  --force     edit pinned weights anyway
```


### zero

set to zero

```text
usage: zero [-h] [--force] sel

set to zero

positional arguments:
  sel

options:
  -h, --help  show this help message and exit
  --force     edit pinned weights anyway
```


### noise

add Gaussian noise

```text
usage: noise [-h] --std STD [--seed SEED] [--force] sel

add Gaussian noise

positional arguments:
  sel

options:
  -h, --help   show this help message and exit
  --std STD
  --seed SEED
  --force      edit pinned weights anyway
```


### clip

clip to [lo, hi]

```text
usage: clip [-h] [--force] sel lo hi

clip to [lo, hi]

positional arguments:
  sel
  lo
  hi

options:
  -h, --help  show this help message and exit
  --force     edit pinned weights anyway
```


### project-out

remove a direction: W ← W − (W v)vᵀ (axis in) or W ← W − v(vᵀW) (axis out)

```text
usage: project-out [-h] [--dir DIR_SPEC] [--pca PCA] [--axis {in,out}]
                   [--force]
                   sel

remove a direction: W ← W − (W v)vᵀ (axis in) or W ← W − v(vᵀW) (axis out)

positional arguments:
  sel

options:
  -h, --help       show this help message and exit
  --dir DIR_SPEC   vector: file.npy/.npz/.txt, tensor[slice], or @sel
  --pca PCA        use the top-k principal directions of the selection
  --axis {in,out}
  --force          edit pinned weights anyway
```


### lowrank

replace with the best rank-k approximation

```text
usage: lowrank [-h] [--force] sel k

replace with the best rank-k approximation

positional arguments:
  sel
  k

options:
  -h, --help  show this help message and exit
  --force     edit pinned weights anyway
```


### graft

copy a tensor region from `model:sel` (or a sel of the current model) into dst

```text
usage: graft [-h] [--allow-resize] [--force] src dst

copy a tensor region from `model:sel` (or a sel of the current model) into dst

positional arguments:
  src             src-model:sel or sel
  dst

options:
  -h, --help      show this help message and exit
  --allow-resize
  --force         edit pinned weights anyway
```


### merge

merge other model(s) into the current one: linear | ties | dare | stock | soup

```text
usage: merge [-h] [--method {linear,ties,dare,stock,soup,fisher}]
             [--weight WEIGHT] [--density DENSITY] [--drop DROP] [--seed SEED]
             [--scan] [--force]
             models [models ...]

merge other model(s) into the current one: linear | ties | dare | stock | soup

positional arguments:
  models                model name(s); an optional trailing selection
                        restricts the merge

options:
  -h, --help            show this help message and exit
  --method {linear,ties,dare,stock,soup,fisher}
  --weight WEIGHT       linear: weight of B; ties/dare: scale of the merged
                        task vector
  --density DENSITY     ties: fraction of entries kept
  --drop DROP           dare: drop rate
  --seed SEED
  --scan                report sign conflicts / norms, write nothing
  --force               edit pinned weights anyway
```


### quantize

symmetric group quantisation to int8 (4- or 8-bit levels) + a `.scales` tensor

```text
usage: quantize [-h] [--bits {4,8}] [--group GROUP] [--force] sel

symmetric group quantisation to int8 (4- or 8-bit levels) + a `.scales` tensor

positional arguments:
  sel

options:
  -h, --help     show this help message and exit
  --bits {4,8}
  --group GROUP
  --force        edit pinned weights anyway
```


### dequant

restore a quantised tensor to float32 from its `.scales`

```text
usage: dequant [-h] [--force] sel

restore a quantised tensor to float32 from its `.scales`

positional arguments:
  sel

options:
  -h, --help  show this help message and exit
  --force     edit pinned weights anyway
```


### commit

apply the staged edit as a patch

```text
usage: commit [-h] [-m MESSAGE]

apply the staged edit as a patch

options:
  -h, --help            show this help message and exit
  -m MESSAGE, --message MESSAGE
                        rationale recorded in the patch
```


### discard

drop the staged edit

```text
usage: discard [-h]

drop the staged edit

options:
  -h, --help  show this help message and exit
```


### patch apply

stage a patch file onto the current model (checks shapes first)

```text
usage: patch apply [-h] [--dry-run] file

stage a patch file onto the current model (checks shapes first)

positional arguments:
  file

options:
  -h, --help  show this help message and exit
  --dry-run
```


## engineer


### new

add a tensor: new <path> <shape> [--init zeros|ones|normal|identity]

```text
usage: new [-h] [--init {zeros,ones,normal,identity}] [--std STD]
           [--seed SEED] [--dtype DTYPE]
           path shape

add a tensor: new <path> <shape> [--init zeros|ones|normal|identity]

positional arguments:
  path
  shape

options:
  -h, --help            show this help message and exit
  --init {zeros,ones,normal,identity}
  --std STD
  --seed SEED
  --dtype DTYPE
```


### delete

remove a tensor

```text
usage: delete [-h] [--force] sel

remove a tensor

positional arguments:
  sel

options:
  -h, --help  show this help message and exit
  --force
```


### resize

change a tensor's shape, padding with a value or cropping

```text
usage: resize [-h] [--pad PAD] [--crop] [--force] sel shape

change a tensor's shape, padding with a value or cropping

positional arguments:
  sel
  shape

options:
  -h, --help  show this help message and exit
  --pad PAD
  --crop      (informational; cropping happens whenever the new shape is
              smaller)
  --force
```


### lora attach

add zero-initialised LoRA factors A (r×in) and B (out×r) for a tensor

```text
usage: lora attach [-h] --rank RANK [--alpha ALPHA] [--seed SEED] sel

add zero-initialised LoRA factors A (r×in) and B (out×r) for a tensor

positional arguments:
  sel

options:
  -h, --help     show this help message and exit
  --rank RANK
  --alpha ALPHA
  --seed SEED
```


### lora merge

fold B·A·(alpha/r) into the base weights and remove the factors

```text
usage: lora merge [-h] [sel]

fold B·A·(alpha/r) into the base weights and remove the factors

positional arguments:
  sel

options:
  -h, --help  show this help message and exit
```


### lora detach

remove LoRA factors without merging

```text
usage: lora detach [-h] [sel]

remove LoRA factors without merging

positional arguments:
  sel

options:
  -h, --help  show this help message and exit
```


### loop

record a repeat-block spec in checkpoint metadata (weightshell.loop = {start, end, k}); tensors unchanged; --clear removes it

```text
usage: loop [-h] [--k K] [--clear] [layers]

record a repeat-block spec in checkpoint metadata (weightshell.loop = {start,
end, k}); tensors unchanged; --clear removes it

positional arguments:
  layers      layer range a:b (half-open) or a single layer

options:
  -h, --help  show this help message and exit
  --k K       how many times the block runs (≥ 1)
  --clear     remove the loop spec
```


### config show

show config.json (or one key)

```text
usage: config show [-h] [key]

show config.json (or one key)

positional arguments:
  key

options:
  -h, --help  show this help message and exit
```


### config set

set a config.json key (value parsed as JSON when possible)

```text
usage: config set [-h] key value

set a config.json key (value parsed as JSON when possible)

positional arguments:
  key
  value

options:
  -h, --help  show this help message and exit
```


## check


### runners

show which runners are installed

```text
usage: runners [-h]

show which runners are installed

options:
  -h, --help  show this help message and exit
```


### run

generate with the current (patched) weights

```text
usage: run [-h] [--max-tokens MAX_TOKENS] [--runner {jax,numpy,mlx,torch}]
           text

generate with the current (patched) weights

positional arguments:
  text

options:
  -h, --help            show this help message and exit
  --max-tokens MAX_TOKENS
  --runner {jax,numpy,mlx,torch}
                        which runner to use (default: mlx, torch, then the
                        built-in jax runner; numpy is an alias for jax)
```


### probe

activation norms per layer, attention patterns per head, or logit-lens top tokens

```text
usage: probe [-h] [--layers LAYERS] [--what {act,attn,logitlens}] [-k K]
             [--runner {jax,numpy,mlx,torch}]
             text

activation norms per layer, attention patterns per head, or logit-lens top
tokens

positional arguments:
  text

options:
  -h, --help            show this help message and exit
  --layers LAYERS       a:b
  --what {act,attn,logitlens}
  -k K
  --runner {jax,numpy,mlx,torch}
                        which runner to use (default: mlx, torch, then the
                        built-in jax runner; numpy is an alias for jax)
```


### check

run a prompt set before and after the current patch; accuracy / loss / token-limit hits

```text
usage: check [-h] [--set PROMPT_SET] [--before BEFORE]
             [--max-tokens MAX_TOKENS] [--runner {jax,numpy,mlx,torch}]

run a prompt set before and after the current patch; accuracy / loss / token-
limit hits

options:
  -h, --help            show this help message and exit
  --set PROMPT_SET      file: one prompt per line, or JSONL {prompt, answer}
  --before BEFORE       snapshot to compare against (default: state before the
                        last patch, or committed state if an edit is staged)
  --max-tokens MAX_TOKENS
  --runner {jax,numpy,mlx,torch}
                        which runner to use (default: mlx, torch, then the
                        built-in jax runner; numpy is an alias for jax)
```


## diagnose


### doctor

scan the model and rank surgical opportunities (writes nothing)

```text
usage: doctor [-h] [--deep] [--prompts PROMPTS] [--acts ACTS]
              [--runner {jax,numpy,mlx,torch}]

scan the model and rank surgical opportunities (writes nothing)

options:
  -h, --help            show this help message and exit
  --deep                α on every 2-D matrix and activation scans when a
                        runner is available
  --prompts PROMPTS     prompt file for activation scans (default: a built-in
                        neutral set; needs a runner)
  --acts ACTS           npz of activations: keys resid.<l> (tokens×hidden)
                        and/or mlp.<l> (tokens×intermediate)
  --runner {jax,numpy,mlx,torch}
```


### super-weights

largest-magnitude entries of early mlp.down_proj matrices, ranked by z-score

```text
usage: super-weights [-h] [--k K] [--prompts PROMPTS] [--acts ACTS]
                     [--runner {jax,numpy,mlx,torch}]

largest-magnitude entries of early mlp.down_proj matrices, ranked by z-score

options:
  -h, --help            show this help message and exit
  --k K
  --prompts PROMPTS     prompt file for activation scans (default: a built-in
                        neutral set; needs a runner)
  --acts ACTS           npz of activations: keys resid.<l> (tokens×hidden)
                        and/or mlp.<l> (tokens×intermediate)
  --runner {jax,numpy,mlx,torch}
```


### alpha

per-matrix heavy-tailed exponent α; flags α < 2 and α > 6

```text
usage: alpha [-h] [path]

per-matrix heavy-tailed exponent α; flags α < 2 and α > 6

positional arguments:
  path        selection (default: all 2-D float tensors)

options:
  -h, --help  show this help message and exit
```


### dormant

MLP units whose normalised activation is ~0 on a prompt set

```text
usage: dormant [-h] [--tau TAU] [--layers LAYERS] [--prompts PROMPTS]
               [--acts ACTS] [--runner {jax,numpy,mlx,torch}]

MLP units whose normalised activation is ~0 on a prompt set

options:
  -h, --help            show this help message and exit
  --tau TAU
  --layers LAYERS
  --prompts PROMPTS     prompt file for activation scans (default: a built-in
                        neutral set; needs a runner)
  --acts ACTS           npz of activations: keys resid.<l> (tokens×hidden)
                        and/or mlp.<l> (tokens×intermediate)
  --runner {jax,numpy,mlx,torch}
```


### directions

difference-of-means direction between two prompt sets at a layer, and which matrices write it

```text
usage: directions [-h] --contrast A B [--save SAVE]
                  [--runner {jax,numpy,mlx,torch}]
                  layer

difference-of-means direction between two prompt sets at a layer, and which
matrices write it

positional arguments:
  layer

options:
  -h, --help            show this help message and exit
  --contrast A B        two prompt files (runner) or two .npy/.npz activation
                        sets (n×hidden)
  --save SAVE           write the unit direction to a .npy file
  --runner {jax,numpy,mlx,torch}
```


### massive

massive activations and attention sinks on a prompt set

```text
usage: massive [-h] [--k K] [--prompts PROMPTS] [--acts ACTS]
               [--runner {jax,numpy,mlx,torch}]

massive activations and attention sinks on a prompt set

options:
  -h, --help            show this help message and exit
  --k K
  --prompts PROMPTS     prompt file for activation scans (default: a built-in
                        neutral set; needs a runner)
  --acts ACTS           npz of activations: keys resid.<l> (tokens×hidden)
                        and/or mlp.<l> (tokens×intermediate)
  --runner {jax,numpy,mlx,torch}
```


### explain

what a recipe does, the heuristic, the paper, when it helps and when it does not

```text
usage: explain [-h] [recipe ...]

what a recipe does, the heuristic, the paper, when it helps and when it does
not

positional arguments:
  recipe

options:
  -h, --help  show this help message and exit
```


### importance

per-weight importance from a prompt set: wanda (|W|·‖input‖) or fisher (squared gradients); stored for pin / merge

```text
usage: importance [-h] [--method {wanda,fisher}] [--prompts PROMPTS]
                  [--top TOP] [--runner {jax,numpy,mlx,torch}]
                  [sel]

per-weight importance from a prompt set: wanda (|W|·‖input‖) or fisher
(squared gradients); stored for pin / merge

positional arguments:
  sel                   tensors to score (default: every layer matrix for
                        wanda, every float tensor for fisher)

options:
  -h, --help            show this help message and exit
  --method {wanda,fisher}
  --prompts PROMPTS     prompt file (default: the built-in neutral set)
  --top TOP             also list the n most important single weights
  --runner {jax,numpy,mlx,torch}
                        which runner to use (default: mlx, torch, then the
                        built-in jax runner; numpy is an alias for jax)
```


### trace

causal tracing: corrupt a prompt, restore one activation at a time, rank what recovers the answer; saves @trace

```text
usage: trace [-h] [--target TARGET] [--corrupt CORRUPT] [--against AGAINST]
             [--what WHAT] [--heads HEADS] [--positions POSITIONS]
             [--noise NOISE] [--samples SAMPLES] [--seed SEED] [--top TOP]
             [--as AS_NAME] [--runner {jax,numpy,mlx,torch}]
             text

causal tracing: corrupt a prompt, restore one activation at a time, rank what
recovers the answer; saves @trace

positional arguments:
  text

options:
  -h, --help            show this help message and exit
  --target TARGET       the answer token to track (default: the clean model's
                        top next token)
  --corrupt CORRUPT     token span a:b to corrupt with noise (default: every
                        token but the last)
  --against AGAINST     instead of noise: a second prompt of the same length;
                        positions where the tokens differ are swapped
  --what WHAT           activations to restore: resid, attn, mlp (comma-
                        separated)
  --heads HEADS         layer: trace the individual attention heads of that
                        layer instead
  --positions POSITIONS
                        where to restore: span, last, or all (one column per
                        token; a single --what)
  --noise NOISE         noise std in units of the embedding std
  --samples SAMPLES     noise draws to average
  --seed SEED
  --top TOP             cells to turn into the @trace selection
  --as AS_NAME          name of the saved selection
  --runner {jax,numpy,mlx,torch}
                        which runner to use (default: mlx, torch, then the
                        built-in jax runner; numpy is an alias for jax)
```


## surgery


### remove-direction

orthogonalise matrices against a direction (loop fix / refusal ablation)

```text
usage: remove-direction [-h] [--dir DIR_SPEC] [--pca PCA] [--axis {in,out}]
                        [--scan] [--apply] [--force]
                        sel

orthogonalise matrices against a direction (loop fix / refusal ablation)

positional arguments:
  sel

options:
  -h, --help       show this help message and exit
  --dir DIR_SPEC
  --pca PCA
  --axis {in,out}
  --scan           report candidates and expected effect; write nothing
                   (default)
  --apply          stage the edit
  --force          edit pinned weights anyway
```


### laser

layer-selective rank reduction; --scan sweeps layers × keep fractions ranked by α-change

```text
usage: laser [-h] [--layers LAYERS] [--types TYPES] [--keep KEEP] [--top TOP]
             [--scan] [--apply] [--force]
             [sel]

layer-selective rank reduction; --scan sweeps layers × keep fractions ranked
by α-change

positional arguments:
  sel              matrices to work on, e.g. layers.1.mlp.down_proj or
                   layers.*.mlp.down_proj (whole tensors); or use
                   --layers/--types

options:
  -h, --help       show this help message and exit
  --layers LAYERS  a:b
  --types TYPES    comma-separated leaf names
  --keep KEEP      keep fraction of the rank (apply: required; scan: restricts
                   the sweep)
  --top TOP
  --scan           report candidates and expected effect; write nothing
                   (default)
  --apply          stage the edit
  --force          edit pinned weights anyway
```


### reinit-dormant

re-initialise dormant MLP units' input weights and zero their output weights

```text
usage: reinit-dormant [-h] [--layers LAYERS] [--tau TAU] [--seed SEED]
                      [--prompts PROMPTS] [--acts ACTS]
                      [--runner {jax,numpy,mlx,torch}] [--scan] [--apply]
                      [--force]

re-initialise dormant MLP units' input weights and zero their output weights

options:
  -h, --help            show this help message and exit
  --layers LAYERS
  --tau TAU
  --seed SEED
  --prompts PROMPTS     prompt file for activation scans (default: a built-in
                        neutral set; needs a runner)
  --acts ACTS           npz of activations: keys resid.<l> (tokens×hidden)
                        and/or mlp.<l> (tokens×intermediate)
  --runner {jax,numpy,mlx,torch}
  --scan                report candidates and expected effect; write nothing
                        (default)
  --apply               stage the edit
  --force               edit pinned weights anyway
```


### transplant

copy one attention head between models of the same geometry: transplant src-model:layers.3.2 layers.5.1

```text
usage: transplant [-h] [--scan] [--apply] [--force] src dst

copy one attention head between models of the same geometry: transplant src-
model:layers.3.2 layers.5.1

positional arguments:
  src         model:layers.L.H (or layers.L.H within the current model)
  dst         layers.L.H

options:
  -h, --help  show this help message and exit
  --scan      report candidates and expected effect; write nothing (default)
  --apply     stage the edit
  --force     edit pinned weights anyway
```


### rank-one-edit

ROME-style rank-one update of an MLP down projection so that key → value

```text
usage: rank-one-edit [-h] --key KEY --value VALUE [--keys-sample KEYS_SAMPLE]
                     [--lam LAM] [--scan] [--apply] [--force]
                     layer

ROME-style rank-one update of an MLP down projection so that key → value

positional arguments:
  layer

options:
  -h, --help            show this help message and exit
  --key KEY             vector spec (intermediate-dim)
  --value VALUE         vector spec (hidden-dim)
  --keys-sample KEYS_SAMPLE
                        .npy/.npz of sampled keys (n × intermediate) for the
                        preservation term
  --lam LAM
  --scan                report candidates and expected effect; write nothing
                        (default)
  --apply               stage the edit
  --force               edit pinned weights anyway
```


### line-scale

LiNeS: scale the staged edit (or a task vector) linearly with depth

```text
usage: line-scale [-h] [--start START] [--end END] [--task-vector TV] [--scan]
                  [--apply] [--force]

LiNeS: scale the staged edit (or a task vector) linearly with depth

options:
  -h, --help        show this help message and exit
  --start START
  --end END
  --task-vector TV  scale a named task vector and stage it instead of the
                    staged edit
  --scan            report candidates and expected effect; write nothing
                    (default)
  --apply           stage the edit
  --force           edit pinned weights anyway
```


### bake-direction

compile a steering vector into weights: add coef·v̂ to a matrix's output (via its bias, or a rank-one update on the mean input)

```text
usage: bake-direction [-h] --dir DIR_SPEC --coef COEF [--prompts PROMPTS]
                      [--mean MEAN_SPEC] [--runner {jax,numpy,mlx,torch}]
                      [--scan] [--apply] [--force]
                      sel

compile a steering vector into weights: add coef·v̂ to a matrix's output (via
its bias, or a rank-one update on the mean input)

positional arguments:
  sel                   matrices whose output to shift, e.g.
                        layers.12.mlp.down_proj

options:
  -h, --help            show this help message and exit
  --dir DIR_SPEC        direction: file.npy | file.npz[:key] | file.txt |
                        @selection | tensor[slice]
  --coef COEF           shift size along v̂ in residual-stream units (negative
                        to steer away)
  --prompts PROMPTS     prompt file for the mean input (default: the built-in
                        neutral set)
  --mean MEAN_SPEC      use this vector as the mean input instead of running
                        prompts
  --runner {jax,numpy,mlx,torch}
                        which runner to use (default: mlx, torch, then the
                        built-in jax runner; numpy is an alias for jax)
  --scan                report candidates and expected effect; write nothing
                        (default)
  --apply               stage the edit
  --force               edit pinned weights anyway
```


### pin

protect weights: later edits that would change them refuse unless --force; --importance pins the top-scored weights

```text
usage: pin [-h] [--unpin] [--list] [--importance] [--top-frac TOP_FRAC]
           [--top TOP]
           [sel]

protect weights: later edits that would change them refuse unless --force;
--importance pins the top-scored weights

positional arguments:
  sel

options:
  -h, --help           show this help message and exit
  --unpin
  --list
  --importance         pin the most important weights from the last
                       `importance` scan of this model
  --top-frac TOP_FRAC  with --importance: fraction of scored weights to pin
  --top TOP            with --importance: number of weights to pin instead of
                       a fraction
```


## extrapolate


### task-vector make

τ = θ_tuned − θ_base, stored in the session under a name

```text
usage: task-vector make [-h] [--name NAME] base tuned

τ = θ_tuned − θ_base, stored in the session under a name

positional arguments:
  base
  tuned

options:
  -h, --help   show this help message and exit
  --name NAME
```


### task-vector apply

stage θ + scale·τ on the current model

```text
usage: task-vector apply [-h] [--scale SCALE] [--force] name

stage θ + scale·τ on the current model

positional arguments:
  name

options:
  -h, --help     show this help message and exit
  --scale SCALE
  --force
```


### task-vector list

list task vectors held in the session

```text
usage: task-vector list [-h]

list task vectors held in the session

options:
  -h, --help  show this help message and exit
```


### extrapolate

ExPO: θ = θ_tuned + α(θ_tuned − θ_base), staged on the current model

```text
usage: extrapolate [-h] [--alpha ALPHA] [--scan] [--apply] [--force]
                   base tuned

ExPO: θ = θ_tuned + α(θ_tuned − θ_base), staged on the current model

positional arguments:
  base
  tuned

options:
  -h, --help     show this help message and exit
  --alpha ALPHA
  --scan         report candidates and expected effect; write nothing
                 (default)
  --apply        stage the edit
  --force        edit pinned weights anyway
```


### grow depth

depth up-scaling: duplicate layers a:b and insert the copy at c

```text
usage: grow depth [-h] --copy COPY --at AT [--scan] [--apply] [--force]

depth up-scaling: duplicate layers a:b and insert the copy at c

options:
  -h, --help   show this help message and exit
  --copy COPY  a:b (half-open)
  --at AT
  --scan       report candidates and expected effect; write nothing (default)
  --apply      stage the edit
  --force      edit pinned weights anyway
```


### grow width

Net2Net widening of MLP layers to n units (function-preserving)

```text
usage: grow width [-h] --to TO [--seed SEED] [--scan] [--apply] [--force] sel

Net2Net widening of MLP layers to n units (function-preserving)

positional arguments:
  sel          layer selection, e.g. layers.3 or layers.*

options:
  -h, --help   show this help message and exit
  --to TO
  --seed SEED
  --scan       report candidates and expected effect; write nothing (default)
  --apply      stage the edit
  --force      edit pinned weights anyway
```


### evolve merge

evolutionary search over per-layer merge coefficients, scored by a metric command

```text
usage: evolve merge [-h] --metric METRIC [--gens GENS] [--pop POP]
                    [--seed SEED] [--force]
                    models [models ...]

evolutionary search over per-layer merge coefficients, scored by a metric
command

positional arguments:
  models

options:
  -h, --help       show this help message and exit
  --metric METRIC  shell command; the candidate checkpoint path is appended;
                   last number on stdout is the fitness (higher is better)
  --gens GENS
  --pop POP
  --seed SEED
  --force
```
