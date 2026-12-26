# Changelog

## 0.1.0 (unreleased)

Initial public release: shell and CLI for reading, writing and engineering checkpoint weights.
Staging, patches (`.wsp`), undo/redo/snapshots, diagnostics (`doctor`, `alpha`, `spectrum --fit`),
surgery recipes (LASER, direction removal, dormant re-init, rank-one edit, transplant), task vectors,
merging (linear, TIES, DARE, model stock, soup), extrapolation, growth, LoRA, and mlx / torch / JAX runners.

Loop spec (`weightshell.loop`) made first-class: `Activations` carries the executed layer order,
so `probe` labels rows per pass, and `dormant`, `directions`, `massive`, `doctor` and head scores
attribute activations to the right layer (final pass for the residual stream, all passes for MLP
units). The mlx and torch runners refuse a looped model instead of ignoring the spec, `runners`
shows which runner honours it, and the jax runner rejects a spec that no longer fits the model.
`loop --clear` removes the spec; `save` warns when .npz/.pt drops metadata; `grow depth` shifts a
loop past the inserted block or refuses to split it. `discard` now also reverts pending config and
metadata edits.

New commands. `blame <sel>` lists the committed patches that touched a region with elements and
‖Δ‖ inside it. `bisect` binary-searches the history for the first patch that turns a metric bad
(external command or prompt-set loss). `importance` scores weights by Wanda (forward pass) or
diagonal Fisher (`jax.grad`); `pin --importance` protects the top-scored weights and
`merge --method fisher` averages models by them. `trace` performs ROME-style causal tracing on
the jax runner (residual, attention, MLP or single heads; span, last or every position) and saves
the best cells as `@trace`. `bake-direction` compiles a steering vector into a matrix's bias or,
without one, as a rank-one update on its mean input. The jax runner gained a patchable forward
pass that also returns per-head and MLP outputs, `fisher_diag`, and `matrix_inputs`.
