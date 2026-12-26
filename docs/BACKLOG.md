# Backlog

Findings from the pre-release code review (December 2026), ranked by value. Nothing here changes
behaviour unless marked **bug**. Line numbers are approximate.

## Bugs

- **F64 tensors lose precision on edit.** `Item.write` (ws/address.py) and `stage()` (ws/staging.py)
  cast floats to float32 before the op, then commit casts back to F64, so untouched elements of an
  edited F64 tensor are no longer bit-equal. Either compute in float64 when the storage dtype is
  F64, or document that F64 is read and saved but computed as F32. patch.py and backend.py docstrings
  currently promise the former.
- **`heads <layer> --score copy` forms a vocab × vocab matrix** (ws/ops/heads.py `copy_score`): for a
  152k vocabulary that is ~185 GB. The docstring describes the hidden-space trace proxy; implement that.
- **`save` refuses staged tensors but not pending config/metadata edits** (ws/commands/session.py),
  so a checkpoint can be written whose config matches no patch. Refuse like `snapshot` now does.
- **`JaxRunner._load_tokenizer` swallows every exception** and falls back to byte tokens; a broken
  `tokenizer.json` silently makes `check` meaningless. Warn or raise `RunnerUnavailable`.
- **`check_pins` swallows `IndexError`/`AddressError`** (ws/commands/common.py): a pin whose slice no
  longer fits after `resize` is silently unprotected.
- `Store._open_pt` needs `.contiguous()` before `.view(torch.int16)` for bf16; `Patch.load` raises a
  raw `KeyError` on an older patch.json; the `record` file handle is never closed on shell exit.

## Features worth doing next

- **Per-pass adapters for `loop`.** All passes of a looped block share one set of weights, so
  there is nothing in the loop to engineer. `lora attach layers.a:b --per-pass` would add
  `<name>.pass<i>.lora_A/B` factors that the jax runner selects by pass (Bae et al. 2024,
  relaxed recursive transformers). Revisit together with `grow depth`, since both add depth
  without training.

## Refactors, in order

1. **One exception base class** (`WsError`) for UsageError, StagingError, StoreError, AddressError,
   OpError, PatchError, RunnerUnavailable. Removes a dozen `except X: raise UsageError(str(e))` wrappers
   across ws/commands/*.py and the `Errors` tuple in common.py.
2. **One staged-write helper.** Eight write commands (ws/commands/write.py) are the same loop around a
   different op; the surgery/extrapolate `--scan/--apply` footer is repeated six times. Add
   `apply_to_selection()` and `scan_or_apply_footer()` to common.py.
3. **Stop hashing the whole model per commit.** `commit()` calls `content_hash()` twice and
   `check_patch` once more; a one-tensor commit reads every tensor from disk and leaves them all cached
   (verified: 26 of 27 reads on the fixture). Hash per tensor from the raw file bytes, cache the
   per-tensor hashes in `Store`, fold them, and add cache eviction to `Store.get`. On a 7B BF16
   checkpoint the current behaviour is ~28 GB resident after the first commit.
4. **Stream `write_safetensors`** instead of building every tensor's bytes in a list; read npz headers
   without materialising arrays in `Store._open_npz`.
5. **Single source for duplicated helpers:** `_f64` (three copies), `fmt_shape`/`fmt_pct`, the
   `--runner` argument (three definitions), install hints, layer-number parsing (`layer_number`,
   `layer_of`, `layer_index`, `rename_layer`), `n_layers` (four spellings), `require_clean(model, verb)`,
   `require_path(p)`, `find_layer_tensor_opt()`.
6. **Split the large modules.** store.py → dtypes / formats / store / model; patch.py → format /
   delta / apply (and route `stage_patch` through `staging.stage()` so it gets the no-op filter and pin
   check); ops/write.py → elementwise / directions / merge / quant. Move `diff`/`commit`/`discard` to a
   commands/staging.py and `pin` to commands/surgery.py so file == group.
7. **Runner weight cache.** `JaxRunner._weights()` re-resolves and re-casts every weight on every
   forward (31 `current_names()` sorts per forward on a 2-layer model). Resolve once, invalidate on
   staging change.
8. **Drop the `numpy` runner alias** before 1.0; rename `NumpyRunner` in tests.

## API consistency to settle before 1.0

- `--as` (load, select) vs `--name` (task-vector make): pick `--as`.
- Count flags: `-n`, `--top`, `--k`, `-k`; thresholds also `--k` (`outliers`, `massive`). Rename
  thresholds to `--threshold`, counts to `-n`.
- `merge` applies by default; every other recipe scans by default; `patch apply` says `--dry-run`.
  Make `--scan` universal.
- `noise --seed` defaults to fresh entropy; every other seed defaults to 0.
- `resize --crop` is a no-op flag; `build_subparser(parent=)` is unused.

## Tests to add

mlx/torch fallback order with a failing installed runner; `.pt` save/load (`pytest.importorskip`);
BF16 and F64 patch export → apply round trips; `patch diff`/`patch show`/`patch export <id>`;
`compare`, `graft`, `quantize`/`dequant`, `lora attach/merge/detach`, `config show/set`,
`new`/`delete`/`resize`, `transplant`, `rank-one-edit`, `line-scale`, `directions`, `massive`,
`super-weights`, `heads --score`, `evolve merge` end to end, undo/redo after `rollback`,
`save --shard-size`, tokenizer file copying. Weak: tests/test_patch.py `assert A or stats > 0` is
vacuous; tests/test_backend.py "jax inputs work too" never calls the op.
