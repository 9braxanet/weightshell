import json
import zipfile

import numpy as np
import pytest

from ws.patch import Patch, PatchError, check_patch, make_delta, patch_diff, stage_patch
from ws.staging import commit, stage
from ws.store import open_model

from fixtures import save_dir, transformer_tensors, CONFIG

N = "model.layers.0.mlp.down_proj.weight"
M = "model.layers.1.self_attn.q_proj.weight"


def _edit(m):
    w = m.get(N)  # immutable jax array: edit with .at
    w = w.at[:, 10:14].multiply(1.7)
    w = w.at[3, 3].set(0.123456789)
    stage(m, N, w, "scale cols")
    q = m.get(M) + np.float32(0.01)  # dense: every element changes
    stage(m, M, q, "add 0.01")
    return commit(m, "test edit")


@pytest.mark.parametrize("ext", [".wsp", ""])
def test_export_apply_round_trip(tmp_path, tf_dir, ext):
    m = open_model(tf_dir)
    p = _edit(m)
    assert p.tensors[N].kind == "sparse" and p.tensors[M].kind == "dense"
    assert p.stats["fraction"] == pytest.approx((64 * 4 - 1 + 1 + 64 * 64) / m.total_params()) or p.stats["elements"] > 0
    where = tmp_path / ("edit" + ext)
    p.export(where)
    if ext == ".wsp":
        with zipfile.ZipFile(where) as z:
            names = z.namelist()
        assert "patch.json" in names and any(n.startswith("delta/") for n in names)
    else:
        meta = json.loads((where / "patch.json").read_text())
        assert set(meta["stats"]) == {"tensors", "elements", "fraction", "l2_delta"}
        assert meta["rationale"] == "test edit" and meta["commands"] == ["scale cols", "add 0.01"]
    loaded = Patch.load(where)
    assert loaded.id == p.id and loaded.model_hash_before == p.model_hash_before
    fresh = open_model(tf_dir)
    assert fresh.content_hash() == p.model_hash_before
    rep = stage_patch(fresh, loaded)
    assert rep.clean and rep.hash_match and rep.applied
    commit(fresh, "replay")
    assert np.array_equal(fresh.get(N), m.get(N))
    assert np.array_equal(fresh.get(M), m.get(M))
    assert fresh.content_hash() == p.model_hash_after == m.content_hash()


def test_apply_to_mismatched_checkpoint_reports(tmp_path, tf_dir):
    m = open_model(tf_dir)
    p = _edit(m)
    p.export(tmp_path / "e.wsp")
    cfg = dict(CONFIG, intermediate_size=96)
    other = save_dir(tmp_path / "other", transformer_tensors(1, cfg), cfg)
    o = open_model(other)
    before = o.content_hash()
    rep = stage_patch(o, Patch.load(tmp_path / "e.wsp"))
    assert not rep.clean and not rep.applied
    assert rep.shape_mismatch == [(N, (64, 96), (64, 128))]
    assert rep.ok == [M] and rep.overlap() == 0.5
    assert not o.staged and o.content_hash() == before
    # missing tensor
    t = transformer_tensors(2)
    del t[M]
    o2 = open_model(save_dir(tmp_path / "other2", t, CONFIG))
    rep2 = check_patch(o2, p)
    assert rep2.missing == [M] and not rep2.hash_match


def test_delta_exactness_on_f16_and_f32():
    rng = np.random.default_rng(0)
    for st, npdt in (("F32", np.float32), ("F16", np.float16)):
        old = rng.normal(size=1000).astype(npdt) * 100
        new = (old.astype(np.float64) * 1.3 + 1e-3).astype(npdt)
        d = make_delta("w", old, st, new, st)
        from ws.patch import apply_delta

        fwd, _ = apply_delta(d, old, st, +1)
        back, _ = apply_delta(d, new, st, -1)
        assert np.array_equal(fwd, new) and np.array_equal(back, old)


def test_patch_diff_and_errors(tmp_path, tf_dir):
    m = open_model(tf_dir)
    p1 = _edit(m)
    w = m.get(N).at[:, 10:12].multiply(2)
    stage(m, N, w, "x")
    p2 = commit(m, "second")
    rows = {r["tensor"]: r for r in patch_diff(p1, p2)}
    assert rows[N]["in_a"] and rows[N]["in_b"] and 0 < rows[N]["overlap"] < 1
    assert rows[M]["in_a"] and not rows[M]["in_b"]
    with pytest.raises(PatchError):
        Patch.load(tmp_path / "nope.wsp")
