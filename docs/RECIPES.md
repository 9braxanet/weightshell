# weightshell recipes

Worked procedures, each a sequence you can paste at the prompt (or save as a `.ws` file and run with
`script`). Replace the fixture-sized addresses with your model's. Every recipe ends with a check and a
commit; skip the commit if the check disagrees. `explain <recipe>` prints the method and paper for any
surgical command.

A **direction** (`--dir`, `--key`, `--value`) can be given as `file.npy`, `file.npz:key`, a text file of
numbers, a saved `@selection`, or a 1-D slice of a tensor such as `layers.12.mlp.down_proj[:, 5]`.

---

## 1. First look at an unfamiliar checkpoint

```
load models/Qwen2.5-0.5B-Instruct --as q
tree --depth 2
config show
alpha
heads layers.12
doctor
```

`alpha` tells you which matrices are trained (α in 2–6) and which look noisy; `doctor` turns every scan
into a ranked to-do list with expected effects. Nothing is written.

## 2. Remove a behaviour mediated by one direction (refusal ablation, loop fix)

Two prompt files: `a.txt` with prompts that trigger the behaviour, `b.txt` with matched prompts that do not.

```
directions layers.12 --contrast a.txt b.txt --save refusal.npy
remove-direction layers.*.self_attn.o_proj --dir refusal.npy --axis out --scan
remove-direction layers.*.mlp.down_proj   --dir refusal.npy --axis out --scan
remove-direction layers.*.self_attn.o_proj --dir refusal.npy --axis out --apply
remove-direction layers.*.mlp.down_proj   --dir refusal.npy --axis out --apply
diff
check --set a.txt
commit -m "orthogonalise o_proj/down_proj against layer-12 contrast direction"
patch export 1 refusal-ablation.wsp
```

`--axis out` stops matrices *writing* the direction into the residual stream; `--axis in` stops them
reading it. The scan shows the energy each matrix holds along the direction, so you can restrict to the
layers that carry it. If `check` shows collateral damage, `undo` and try a narrower layer range or
`line-scale` the edit toward deep layers. Basis: Arditi et al. 2024; Takehi et al. 2026.

## 3. LASER: denoise late MLP matrices

```
laser --scan --layers 16:24 --types mlp.down_proj
laser --layers 20:24 --types mlp.down_proj --keep 0.3 --apply
check --set facts.jsonl
commit -m "LASER keep 0.3 on layers 20-23 down_proj"
```

The scan ranks (layer, keep) pairs by how far the heavy-tail exponent moves towards the healthy band;
a `score 0` row says the fit sees nothing to gain. `check` with `{prompt, answer}` JSONL scores answer
accuracy before and after. Basis: Sharma et al. 2023.

## 4. Protect what must not move, then sweep

```
super-weights --k 6
pin layers.2.mlp.down_proj[3, 40]          # from the super-weights table
pin embed_tokens
pin lm_head
noise layers.*.mlp.* --std 0.002 --seed 1   # or any bulk operation
diff
```

Any edit that touches a pinned region is refused unless `--force`. `pin --list` shows pins; `pin --unpin <sel>`
removes them. Basis: Yu et al. 2024 (super weights).

## 5. Recycle dormant neurons (plasticity)

```
dormant --prompts corpus.txt --tau 0.025
reinit-dormant --prompts corpus.txt --scan
reinit-dormant --prompts corpus.txt --apply
check --set corpus.txt
commit -m "reinit dormant MLP units (tau 0.025)"
```

Dormant units get fresh input weights and zeroed output weights, so the function is unchanged at the
moment of the edit and the units can learn again under later training. Basis: Sokar et al. 2023.

## 6. Move a capability between models (task vector)

```
load models/base --as base
load models/tuned --as tuned
use base
compare base tuned --by layer
task-vector make base tuned --name cap
task-vector apply cap --scale 1.0            # add it;  --scale -1.0 removes it from a model that has it
line-scale --task-vector cap --start 0.2 --end 1.0 --apply   # optional: spare shallow layers
check --set cap-eval.jsonl
commit -m "add task vector 'cap' (LiNeS 0.2→1.0)"
patch export 1 cap.wsp
```

`cap.wsp` now *is* the capability: it records the base hash, so `patch apply cap.wsp` on another copy
of the same base checks that it fits. Scaling beyond 1 extrapolates; `extrapolate base tuned --alpha a
--scan` shows how far each layer would travel. Basis: Ilharco et al. 2022; Wang et al. 2024 (LiNeS); Zheng
et al. 2024 (ExPO).

## 7. Merge several fine-tunes

```
load models/base --as base
load models/math --as math
load models/code --as code
use base
merge math code --method ties --density 0.3 --scan      # sign conflicts per tensor
merge math code --method ties --density 0.3 --weight 1.0
check --set mixed.jsonl
commit -m "TIES merge math+code, density 0.3"
```

`linear` interpolates with one other model (`--weight`); `ties`/`dare`/`soup` take several; `stock`
anchors to the base. A trailing selection restricts the merge to part of the model, for example
`merge math --method linear --weight 0.5 layers.1[2-9].*`. For a searched merge:

```
evolve merge math code --metric "python eval.py" --gens 10 --pop 8
```

`--metric` is a shell command; the candidate checkpoint path is appended and the last number on its stdout
is the fitness. Basis: Yadav et al. 2023 (TIES); Yu et al. 2023 (DARE); Akiba et al. 2024.

## 8. Borrow one attention head

```
load models/donor --as donor
use base
heads layers.9                               # in base
transplant donor:layers.9.3 layers.9.3 --scan
transplant donor:layers.9.3 layers.9.3 --apply
probe "some text" --what attn --layers 9:10
commit -m "transplant head 9.3 from donor"
```

Same geometry required (hidden size, heads, KV heads). The scan prints per-slice norms and the
distance between source and destination.

## 9. Edit a fact (rank-one edit)

```
rank-one-edit layers.14 --key key.npy --value value.npy --keys-sample keys.npz --scan
rank-one-edit layers.14 --key key.npy --value value.npy --keys-sample keys.npz --apply
check --set fact.jsonl
commit -m "ROME edit layer 14"
```

`--key` is an intermediate-dimension vector (the MLP's activation for the subject), `--value` a
hidden-dimension vector (what the layer should write); `--keys-sample` is an `n × intermediate` sample of
ordinary keys for the preservation term, `--lam` its weight. Basis: Meng et al. 2022.

## 10. Grow the model

```
grow depth --copy 12:18 --at 18 --scan          # duplicate layers 12–17 after layer 17
grow depth --copy 12:18 --at 18 --apply
config show num_hidden_layers
grow width layers.* --to 6144 --scan            # Net2Net widening, function-preserving
loop 12:18 --k 2                                # runner repeats the block twice (metadata only)
save models/grown
```

Depth up-scaling updates `num_hidden_layers`; widening preserves the function at the moment of the edit.
`loop` records `weightshell.loop = {start, end, k}` in the checkpoint metadata. The jax runner honours it
and `probe --what act` shows one row per pass; `loop --clear` removes it. Issue `loop` after `grow depth`,
or let `grow depth` shift the block for you (it refuses to insert layers inside a looped block).
Basis: Kim et al. 2023 (SOLAR); Chen et al. 2015 (Net2Net).

## 11. Build a library entry (ship a patch)

```
load models/base --as base
load work/fused --as tuned
use base
task-vector make base tuned --name entry
task-vector apply entry --scale 1.0
commit -m "cyber/qwen2.5-0.5b-instruct/v1: LoRA post-training on <dataset>"
patch export 1 library/entry.wsp
patch show library/entry.wsp
```

To verify an entry before sharing it, apply the exported `.wsp` to a clean copy of the base and
score held-out loss with `check`. A patch is a safe unit to share: it carries the base hash, the
commands and the rationale, and applies bit-exactly.

## 12. Locate a behaviour, then edit only there

```
trace "The Eiffel Tower is in" --target " Paris" --what resid,attn,mlp
trace "The Eiffel Tower is in" --target " Paris" --heads layers.15
rank-one-edit layers.15 --key @k --value @v --scan     # aim the edit at the layer trace found
importance --method wanda
pin --importance --top-frac 0.005                        # protect the most important weights first
laser @trace --keep 0.5 --scan                           # or operate on exactly the traced matrices
```

`trace` corrupts the subject tokens and restores one layer's residual stream, attention output or
MLP output at a time; the cells that recover the answer become `@trace`. `--against "<prompt2>"`
replaces the noise with a minimal-pair prompt of the same length, which gives sharper results.
Basis: Meng et al. 2022 (ROME causal tracing); Sun et al. 2023 (Wanda).

## 13. Bake a steering vector into the weights

```
directions 12 --contrast polite.txt rude.txt --save v.npy
bake-direction layers.12.mlp.down_proj --dir v.npy --coef -2 --scan
bake-direction layers.12.mlp.down_proj --dir v.npy --coef -2 --apply
check --set prompts.txt
commit -m "steer away from v by 2 units at layer 12"
```

With a bias on the matrix the shift is exact; without one it is a rank-one update on the matrix's
mean input, and the scan's "coef multiple per token" column shows how uniform the baked shift will
be (1.00 ± small is good). Basis: Turner et al. 2023 (ActAdd).

## 14. Find the patch that broke the model

```
check --set prompts.txt                                  # worse than before, but which of 20 edits did it?
bisect --set prompts.txt                                 # ~5 evaluations
blame layers.15.self_attn.o_proj                         # every patch that touched this matrix, and why
patch show <id>
undo                                                     # or rollback to a snapshot taken before it
```

`bisect` accepts an external metric too: `--metric "python score.py"` runs the command on a saved
copy of each probed state and reads the last number it prints (`--lower-is-better` if needed).

## 15. Make a session reproducible

```
record edits.ws
...                      # work
stop
```

Later: `ws -m models/base script edits.ws`. Combine with `snapshot` before risky steps and `rollback` to
return. Every committed patch also lists the commands that produced it (`patch show <id>`).
