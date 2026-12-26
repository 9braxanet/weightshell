"""`explain <recipe>`: what it does in three sentences, the heuristic it rests on, the paper,
when it helps, and when it does not."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Recipe:
    what: str
    heuristic: str
    paper: str
    helps: str
    not_: str
    command: str = ""


RECIPES: dict[str, Recipe] = {
    "doctor": Recipe(
        what="Runs every weight-only scan (super weights, shared output directions, dormant units, α, outlier channels) and, when activations are available, the activation scans (massive activations, attention sinks, activation-confirmed super weights). Each finding names a site, what was seen, the recipe to try and the expected effect. It writes nothing.",
        heuristic="Each scan has a rule-of-thumb confidence; the list is sorted by it. Treat the order as a reading order, not a verdict.",
        paper="composite — see the basis column per finding",
        helps="as the first command on an unfamiliar checkpoint, or after a merge / fine-tune to see what changed structurally",
        not_="it cannot see behaviour; a clean doctor report says nothing about task accuracy — use `check`",
        command="doctor [--deep] [--prompts file | --acts file.npz] [--runner r]",
    ),
    "super-weights": Recipe(
        what="Finds the handful of individual weights whose removal collapses the model. Weight-only, they are the largest-magnitude entries of early-layer mlp.down_proj matrices, ranked by z-score; with activations they are confirmed by a massive activation in the channel they write. Prints site, value and how far the entry stands above the next one.",
        heuristic="super weights sit in down projections of the first few layers and create massive activations downstream",
        paper="Yu et al. 2024, The Super Weight in Large Language Models — arXiv:2411.07191",
        helps="before quantising or pruning: `pin` them so nothing touches them",
        not_="small or synthetic models rarely have them; a large z-score alone is not proof — confirm with activations or `check`",
        command="super-weights [--k 6] [--acts file]",
    ),
    "alpha": Recipe(
        what="Fits a power law to the tail of each matrix's eigenvalue spectrum (ESD of WᵀW) and reports the exponent α. α < 2 is flagged as over-correlated / over-fit, α > 6 as under-trained. The fit is the Clauset–Shalizi–Newman MLE with the KS-minimising xmin.",
        heuristic="heavy-tailed self-regularisation: well-trained matrices have 2 ≤ α ≤ 6",
        paper="Martin & Mahoney 2018, Implicit Self-Regularization in Deep Neural Networks — arXiv:1810.01075",
        helps="ranking layers for LASER, spotting untrained or collapsed matrices after a merge",
        not_="small matrices (< ~100 singular values) give noisy α; the bands are heuristics, not thresholds to optimise",
        command="alpha [path]",
    ),
    "dormant": Recipe(
        what="Scores every MLP unit by its mean |activation| on a prompt set, normalised by the layer mean, and reports units at or below τ. Needs activations: a runner, or an npz of MLP activations. Prints counts per layer and the worst units.",
        heuristic="units that never fire contribute nothing and can be reset without changing the function",
        paper="Sokar et al. 2023, The Dormant Neuron Phenomenon in Deep RL — arXiv:2302.12902",
        helps="models that will be trained further (reset frees capacity); diagnosing capacity loss after pruning or merging",
        not_="units dormant on a narrow prompt set may be alive elsewhere — use a broad set; pointless if no further training follows",
        command="dormant [--tau 0.025] [--prompts file | --acts file]",
    ),
    "directions": Recipe(
        what="Computes the difference-of-means direction between residual activations on two prompt sets (A minus B) at a chosen site and reports how well it separates them (d'). Then lists the output matrices (down_proj, o_proj) that write that direction, by energy share. The direction can be saved to a file for remove-direction.",
        heuristic="single behaviours (refusal, looping) are often mediated by one residual-stream direction",
        paper="Arditi et al. 2024, Refusal in LMs is mediated by a single direction — arXiv:2406.11717; Takehi et al. 2026, Sparks of Weight-Space Programming",
        helps="finding the direction behind a contrast you can elicit with prompts",
        not_="if the two sets differ in many ways the direction is a mixture; check d' and inspect writers before removing anything",
        command="directions <layer> --contrast A B [--save dir.npy] [--acts file]",
    ),
    "massive": Recipe(
        what="Finds activations hundreds of times larger than the layer median (massive activations) and measures how much attention flows to position 0 (attention sinks). Needs activations.",
        heuristic="trained LLMs carry a few fixed massive activations that act as attention-sink bias terms",
        paper="Sun et al. 2024 — arXiv:2402.17762; Xiao et al. 2023 (StreamingLLM) — arXiv:2309.17453",
        helps="deciding which channels to protect during quantisation; understanding attention-sink behaviour",
        not_="these are not bugs to remove; zeroing them usually breaks the model",
        command="massive [--prompts file | --acts file]",
    ),
    "heads": Recipe(
        what="Per-head norms of Q, K, V, O and the composed QK and OV circuits, or with --score a behavioural score: induction (attention from a repeated token to the token after its previous occurrence), prev (attention to the previous token) and copy (positive-eigenvalue share of the OV circuit through the vocabulary).",
        heuristic="induction = previous-token head in an earlier layer composing with a head that attends by the repeated-token rule",
        paper="Elhage et al. 2021, A Mathematical Framework for Transformer Circuits; Olsson et al. 2022, In-context Learning and Induction Heads",
        helps="choosing heads to transplant, protect or ablate",
        not_="scores on synthetic sequences are a proxy; GQA shares K/V across heads so per-head numbers are partly shared",
        command="heads <layer> [--score induction|copy|prev]",
    ),
    "remove-direction": Recipe(
        what="Orthogonalises the selected matrices against a direction v: on the output axis W ← W − v(vᵀW) so the matrix can no longer write v; on the input axis W ← W − (Wv)vᵀ so it can no longer read it. --scan prints the energy each matrix holds along v and the norm it would lose. The loop fix and refusal ablation are this recipe with different directions.",
        heuristic="removing the direction from every matrix that writes it removes the behaviour it mediates",
        paper="Arditi et al. 2024 — arXiv:2406.11717; Takehi et al. 2026",
        helps="suppressing one behaviour with a tiny, reversible, explainable patch",
        not_="when the behaviour is distributed over many directions, or when v also carries useful signal (check `check` afterwards)",
        command="remove-direction <sel> --dir <spec> [--axis in|out] [--scan | --apply]",
    ),
    "laser": Recipe(
        what="Layer-selective rank reduction: replaces a matrix by its best rank-k approximation with k = keep × min(shape). --scan sweeps layers × keep-fractions and ranks them by how much the ESD α moves towards the healthy band (weight-only). --apply stages the chosen truncations.",
        heuristic="late-layer MLP matrices store noisy high-order components; removing them can improve factual recall",
        paper="Sharma et al. 2023, The Truth is in There — arXiv:2312.13558",
        helps="late MLP down projections of large models; weight-only α ranking picks where to look, `check` decides",
        not_="attention matrices and early layers usually get worse; small models have little redundancy to remove",
        command="laser [--layers a:b] [--types mlp.down_proj] [--keep f] [--scan | --apply]",
    ),
    "pin": Recipe(
        what="Marks weight regions as protected. Any later write, recipe or quantisation that would change a pinned element refuses unless --force is given. Pins live in the session (and snapshots) and are listed with `pin --list`.",
        heuristic="a few weights matter far more than their share; protect them explicitly",
        paper="Yu et al. 2024 — arXiv:2411.07191",
        helps="before laser, merge or quantize on a model with super weights",
        not_="pins are not written to the checkpoint; they only guard this session",
        command="pin <sel> | pin --list | pin <sel> --unpin",
    ),
    "reinit-dormant": Recipe(
        what="For dormant units, re-initialises the input rows (gate/up) from the live rows' distribution and zeroes the output columns (down). The network function is unchanged at the moment of reset because the reset units write nothing; training can then recruit them.",
        heuristic="dormant units are wasted capacity; resetting them is free",
        paper="Sokar et al. 2023 — arXiv:2302.12902; Dohare et al. 2024 (continual backprop)",
        helps="before further training of a model that lost capacity",
        not_="without further training it changes nothing useful",
        command="reinit-dormant [--layers a:b] [--tau t] [--prompts file | --acts file] [--scan | --apply]",
    ),
    "transplant": Recipe(
        what="Copies one attention head (its q, k, v slices and o columns) from a layer of one model into a head of another model with the same geometry. --scan compares the two heads' norms and circuit norms first. For GQA the k/v slices of the shared KV head are copied, so neighbouring heads sharing that KV head are affected.",
        heuristic="heads are modular enough that a useful head (e.g. an induction head) can be moved between siblings",
        paper="—",
        helps="moving a well-behaved head between fine-tunes of the same base",
        not_="between models with different bases or rotary settings the copied head is noise",
        command="transplant <src-model:layer.head> <dst layer.head> [--scan | --apply]",
    ),
    "rank-one-edit": Recipe(
        what="ROME-style update of an MLP down projection so that a key vector k maps to a value vector v: W' = W + (v − Wk)(C⁻¹k)ᵀ/(kᵀC⁻¹k), with C the covariance of a sample of keys (identity when none is given). The update is rank one, exact for k, and least-squares-minimal on the sampled keys.",
        heuristic="facts are stored as key→value associations in mid-layer MLPs",
        paper="Meng et al. 2022, Locating and Editing Factual Associations in GPT — arXiv:2202.05262",
        helps="targeted association edits when you can compute k (the MLP activation for the subject) and v (the residual that produces the desired output)",
        not_="finding k and v needs a runner and an optimisation ROME performs; without a key sample the preservation term is weak",
        command="rank-one-edit <layer> --key <vec> --value <vec> [--keys-sample file] [--scan | --apply]",
    ),
    "line-scale": Recipe(
        what="LiNeS: scales the staged edit (or a task vector) linearly with depth — shallow layers keep little of the change (start), deep layers keep most (end). Embeddings get the start factor, final norm / lm_head the end factor.",
        heuristic="fine-tuning changes to shallow layers hurt general ability more than changes to deep layers",
        paper="Wang et al. 2024, LiNeS — arXiv:2410.17146",
        helps="after task-vector apply, extrapolate or merge, to reduce forgetting",
        not_="for edits confined to one layer the scaling is just a constant",
        command="line-scale [--start 0.0 --end 1.0] [--task-vector name] [--scan | --apply]",
    ),
    "task-vector": Recipe(
        what="`task-vector make base tuned` stores τ = θ_tuned − θ_base as a named object in the session; `task-vector apply name --scale k` stages θ + k·τ on the current model. Negative scales forget; several applications add.",
        heuristic="fine-tuning deltas compose linearly",
        paper="Ilharco et al. 2022, Editing Models with Task Arithmetic — arXiv:2212.04089",
        helps="transferring a fine-tune to a sibling checkpoint, scaling it, or subtracting it",
        not_="across different bases, or when the delta is large relative to the weights",
        command="task-vector make <base> <tuned> [--name n] | task-vector apply <name> --scale k | task-vector list",
    ),
    "extrapolate": Recipe(
        what="ExPO: θ = θ_tuned + α(θ_tuned − θ_base), stepping beyond the fine-tune along its own direction. --scan reports norm growth per layer for several α (and loss on a prompt set when a runner is available); --apply stages the extrapolated weights on the current model.",
        heuristic="an under-trained alignment fine-tune is a partial step; continuing the step improves alignment cheaply",
        paper="Zheng et al. 2024, Model Extrapolation Expedites Alignment — arXiv:2404.16792",
        helps="SFT→DPO style pairs; small α (0.1–0.5)",
        not_="large α diverges; pairs that differ in more than one training stage",
        command="extrapolate <base> <tuned> --alpha a [--scan | --apply]",
    ),
    "merge": Recipe(
        what="Merges one or more models into the current one: linear (interpolation), ties (trim each task vector to the top density, elect signs, average agreeing values), dare (drop a random fraction and rescale), stock (angle-based interpolation between base and the fine-tune centroid), soup (uniform average). --scan reports norms and, for ties, the sign-conflict rate.",
        heuristic="fine-tunes of one base live in a shared low-loss basin, so their deltas can be combined",
        paper="Yadav et al. 2023 (TIES) 2306.01708; Yu et al. 2023 (DARE) 2311.03099; Jang et al. 2024 (Model Stock) 2403.19522; Wortsman et al. 2022 (soups) 2203.05482",
        helps="combining fine-tunes of the same base",
        not_="different bases or geometries; stock needs ≥ 2 fine-tunes",
        command="merge <models…> [path] --method linear|ties|dare|stock|soup [--weight w] [--scan]",
    ),
    "grow depth": Recipe(
        what="Depth up-scaling: duplicates a block range and inserts the copy at a position, renumbering later layers and updating num_hidden_layers. The duplication is recorded in metadata.",
        heuristic="repeating middle blocks preserves most of the function and gives continued pre-training more capacity",
        paper="Kim et al. 2023, SOLAR 10.7B — arXiv:2312.15166",
        helps="before continued pre-training",
        not_="as-is the grown model is worse until trained; runners that read num_hidden_layers must handle the new count",
        command="grow depth --copy a:b --at c [--scan | --apply]",
    ),
    "grow width": Recipe(
        what="Net2Net widening of an MLP: new units duplicate randomly chosen existing units in gate/up, and the down-projection columns of each original and its copies are divided by the copy count, so the function is preserved exactly. Updates intermediate_size when every layer has the new width.",
        heuristic="function-preserving growth lets training continue from the same point with more capacity",
        paper="Chen et al. 2015, Net2Net — arXiv:1511.05641",
        helps="before continued training; widening all layers keeps the checkpoint loadable",
        not_="widening one layer only leaves intermediate_size inconsistent for standard loaders",
        command="grow width <layer-sel> --to n [--scan | --apply]",
    ),
    "loop": Recipe(
        what="Records a repeat-block specification (start, end, k) in the checkpoint metadata as weightshell.loop; tensors are unchanged. The built-in jax runner runs the block k times and `probe` labels activations per pass; the mlx and torch runners refuse to load a looped model instead of silently ignoring the spec. `loop --clear` removes it; `grow depth` shifts it past inserted layers or refuses to split it. All passes share the same weights: there are no per-pass adapters yet.",
        heuristic="running middle blocks several times is a cheap form of extra depth",
        paper="Dehghani et al. 2018 (Universal Transformers); Bae et al. 2024 (relaxed recursive transformers)",
        helps="experimenting with latent recursion on a runner that supports it",
        not_="untrained loops usually degrade the model; it is a spec, not a trained change",
        command="loop a:b --k K",
    ),
    "trace": Recipe(
        what="Causal tracing. Runs the prompt clean, corrupts part of it (noise on a token span, or a swap against a second prompt), then restores one activation at a time — the residual stream, the attention output or the MLP output of one layer, or one head — at the corrupted span or the last token, and measures how much of the answer probability comes back. The best cells become the @trace selection so the next command can edit exactly those matrices.",
        heuristic="the layer and position whose clean activation restores the answer is where that fact or behaviour is computed or carried",
        paper="Meng et al. 2022, Locating and Editing Factual Associations in GPT (ROME) — arXiv:2202.05262; Heimersheim & Nanda 2024, How to use and interpret activation patching — arXiv:2404.15255",
        helps="finding the layers to target with rank-one-edit, remove-direction, bake-direction or laser; checking that an edit moved the computation",
        not_="recovery above 1 or below 0 is normal on small models; noise corruption on a byte tokenizer is crude — prefer --against with a minimal-pair prompt",
        command="trace \"<prompt>\" [--target tok] [--corrupt a:b | --against \"<prompt2>\"] [--what resid,attn,mlp] [--heads L] [--positions span,last|all]",
    ),
    "importance": Recipe(
        what="Scores every weight of the selected matrices on a prompt set. wanda: |W_ij| × ‖X_j‖₂, the weight times the norm of the input feature it reads (needs only a forward pass). fisher: the squared gradient of the next-token loss with respect to each weight, averaged over prompts (a backward pass through JAX). The scores stay in the session and feed `pin --importance` and `merge --method fisher`.",
        heuristic="a weight matters when it is large and its input is active (wanda), or when the loss is sensitive to it (fisher)",
        paper="Sun et al. 2023, A Simple and Effective Pruning Approach for LLMs (Wanda) — arXiv:2306.11695; Matena & Raffel 2022, Merging Models with Fisher-Weighted Averaging — arXiv:2111.09832",
        helps="protecting what matters before laser / quantize / merge (pin), merging models by what each one knows (fisher merge), choosing prune candidates",
        not_="scores depend on the prompt set — a neutral set finds general importance, a task set finds task weights; fisher needs the jax runner and the whole model's gradient in memory",
        command="importance [sel] --method wanda|fisher [--prompts f] [--top n]",
    ),
    "bake-direction": Recipe(
        what="Compiles a steering vector into the weights. If the matrix has a bias, coef·v̂ is added to it, which shifts every token's output exactly. Otherwise a rank-one update coef·v̂ ⊗ μ/(μ·μ) is added, where μ is the matrix's mean input on a prompt set: the output shifts by coef·v̂ on the mean input and in proportion to (a·μ)/(μ·μ) on others. The scan reports that proportion's spread so you can see how uniform the baked shift will be.",
        heuristic="activation steering adds a constant vector to the residual stream at inference; a constant output shift of a writer matrix is the same thing stored in the weights",
        paper="Turner et al. 2023, Activation Addition (ActAdd) — arXiv:2308.10248; Arditi et al. 2024 (refusal direction) — arXiv:2406.11717",
        helps="persisting a steering vector found with `directions` or taken from a paper, without a runtime hook; steering away (negative coef) from a direction you would rather not remove entirely",
        not_="the rank-one form is only exact on the mean input — check the coef spread and `check` the behaviour; large coef values distort unrelated tokens",
        command="bake-direction <sel> --dir <spec> --coef c [--prompts f | --mean v.npy] [--scan | --apply]",
    ),
    "bisect": Recipe(
        what="Binary search over the committed patch history for the first patch after which a metric turns bad. Each probed state is the model with the later patches temporarily reverted; the metric is an external command run on a saved copy of that state, or the mean loss on a prompt set via a runner.",
        heuristic="git bisect for weights: log₂(n) evaluations find the culprit among n patches",
        paper="—",
        helps="after a long session when `check` is worse and you do not know which edit did it",
        not_="needs a metric that separates the first and last state; a noisy metric needs a threshold (--threshold)",
        command="bisect --metric \"<cmd>\" | --set prompts [--good i] [--bad j] [--threshold t]",
    ),
    "blame": Recipe(
        what="Lists the committed patches that touched an addressed region, with the number of elements and the delta norm inside the region, the rationale and the first command of each.",
        heuristic="git blame for weights: every patch stores exact per-element deltas, so provenance is a lookup",
        paper="—",
        helps="before editing a region: who touched it and why; after `trace` finds a site: which of your edits already changed it",
        not_="it sees committed patches only, not the staged edit or an un-recorded `save`",
        command="blame <sel>",
    ),
    "evolve merge": Recipe(
        what="Evolutionary search over per-layer merge coefficients between the current model and the given models. Each candidate checkpoint is written to a temporary directory and scored by a user-supplied metric command (its last number on stdout; higher is better). The best candidate is staged as an edit.",
        heuristic="per-layer coefficients beat global ones, and a black-box metric can guide the search",
        paper="Akiba et al. 2024, Evolutionary Optimization of Model Merging Recipes — arXiv:2403.13187",
        helps="when you have a cheap, honest metric script",
        not_="expensive metrics; few generations find little; the metric must not be the test set",
        command="evolve merge <models…> --metric '<cmd>' [--gens n] [--pop p]",
    ),
    "project-out": Recipe(
        what="The primitive under remove-direction: removes one direction (from a file, a tensor column, or the top principal components) from a matrix on the chosen axis.",
        heuristic="see remove-direction",
        paper="see remove-direction",
        helps="off-recipe surgery",
        not_="—",
        command="project-out <sel> --dir <spec> | --pca k [--axis in|out]",
    ),
    "spectrum": Recipe(
        what="Singular values of a matrix and, with --fit, the ESD power-law exponent α with its verdict band.",
        heuristic="see alpha",
        paper="see alpha",
        helps="looking at one matrix in detail",
        not_="—",
        command="spectrum <sel> [--fit]",
    ),
}


def explain(name: str) -> str:
    key = name.strip()
    if key not in RECIPES:
        alts = [k for k in RECIPES if k.startswith(key)]
        if len(alts) == 1:
            key = alts[0]
        else:
            raise KeyError(f"no recipe {name!r}; recipes: {', '.join(RECIPES)}")
    r = RECIPES[key]
    lines = [f"{key}" + (f"  —  {r.command}" if r.command else ""), "", f"  what       {r.what}", f"  heuristic  {r.heuristic}", f"  paper      {r.paper}", f"  helps      {r.helps}", f"  not        {r.not_}"]
    return "\n".join(lines)
