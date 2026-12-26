"""remove-direction leaves W v ≈ 0; laser rank; pin blocks edits; reinit-dormant is
function-preserving on a synthetic activation set; rank-one-edit maps key → value."""
import numpy as np
import pytest

from ws.ops import surgery as S
from ws.ops.diagnose import dormant_units
from ws.ops.write import OpError
from ws.staging import Session, StagingError

rng = np.random.default_rng(0)


def test_remove_direction_leaves_wv_zero():
    w = rng.normal(size=(64, 128))
    v = rng.normal(size=64)
    u = v / np.linalg.norm(v)
    scan = S.direction_scan(w, v, "out")
    assert 0 < scan["energy_share"] < 1 and scan["norm_after"] < scan["norm_before"]
    out = S.remove_direction(w, v, "out")
    assert np.linalg.norm(u @ out) < 1e-5  # the matrix can no longer write v
    assert np.isclose(np.linalg.norm(out), scan["norm_after"], rtol=1e-5)
    vin = rng.normal(size=128)
    out2 = S.remove_direction(w, vin, "in")
    assert np.linalg.norm(out2 @ (vin / np.linalg.norm(vin))) < 1e-5


def test_laser_rank_and_scan():
    w = rng.normal(size=(60, 90))
    cands = S.laser_scan("w", w, keeps=(0.1, 0.5))
    assert [c.rank_after for c in cands] == [6, 30]
    for c in cands:
        assert np.linalg.matrix_rank(S.laser_apply(w, c.keep), tol=1e-6) == c.rank_after
        assert 0 < c.energy_kept <= 1
    assert S.laser_rank((60, 90), 0.5) == 30 and S.laser_rank((60, 90), 0.001) == 1
    assert S.band_distance(1.5) == 0.5 and S.band_distance(3) == 0 and S.band_distance(7) == 1


def test_pin_blocks_edits(tf_dir):
    from ws.commands.common import check_pins

    sess = Session()
    m = sess.load(str(tf_dir))
    sel = sess.select("layers.0.mlp.down_proj[0, 0:4]")
    m.pins.append(sel.items[0])
    n = "model.layers.0.mlp.down_proj.weight"
    old = m.get(n)
    new = old * 2
    with pytest.raises(StagingError):
        check_pins(m, n, old, new, force=False)
    check_pins(m, n, old, new, force=True)  # --force
    elsewhere = old.at[5, 5].set(0)  # immutable jax array: edit with .at
    check_pins(m, n, old, elsewhere, force=False)  # untouched pin region is fine
    with pytest.raises(StagingError):
        check_pins(m, n, old, np.zeros((64, 130), dtype=np.float32), force=False)  # shape change


def test_reinit_dormant_is_function_preserving():
    inter, hidden = 64, 32
    gate = rng.normal(0, 0.2, (inter, hidden)).astype(np.float32)
    up = rng.normal(0, 0.2, (inter, hidden)).astype(np.float32)
    down = rng.normal(0, 0.2, (hidden, inter)).astype(np.float32)
    dead = np.array([3, 7, 8, 20, 41])
    gate[dead] = 0  # these units never fire: silu(0)·up x = 0
    x = rng.normal(size=(200, hidden))
    acts = (lambda g: g / (1 + np.exp(-g)))(x @ gate.T) * (x @ up.T)
    idx, scores = dormant_units(acts, tau=0.025)
    assert set(idx.tolist()) == set(dead.tolist())
    g2, u2, d2 = S.reinit_dormant(gate, up, down, idx, seed=1)
    assert np.all(d2[:, dead] == 0) and np.any(g2[dead] != 0) and np.any(u2[dead] != up[dead])
    assert np.array_equal(d2[:, np.setdiff1d(np.arange(inter), dead)], down[:, np.setdiff1d(np.arange(inter), dead)])
    before = S.mlp_forward(x, gate, up, down)
    after = S.mlp_forward(x, g2, u2, d2)
    assert np.allclose(before, after, atol=1e-6)
    # the reset units now fire (they are trainable again)
    acts2 = (lambda g: g / (1 + np.exp(-g)))(x @ g2.T) * (x @ u2.T)
    assert np.abs(acts2[:, dead]).mean() > 0.01


def test_rank_one_edit_maps_key_to_value():
    w = rng.normal(size=(32, 48)).astype(np.float32)
    k = rng.normal(size=48)
    v = rng.normal(size=32)
    w2, st = S.rank_one_edit(w, k, v)
    assert np.allclose(w2.astype(np.float64) @ k, v, atol=1e-4)
    assert np.linalg.matrix_rank(w2.astype(np.float64) - w, tol=1e-5) == 1
    sample = rng.normal(size=(500, 48))
    w3, st3 = S.rank_one_edit(w, k, v, keys_sample=sample, lam=1e-2)
    assert np.allclose(w3.astype(np.float64) @ k, v, atol=1e-3)
    assert "sample_drift" in st3 and st3["sample_drift"] < 1
    with pytest.raises(OpError):
        S.rank_one_edit(w, np.ones(5), v)


def test_line_scale_factors():
    assert S.line_scale_factor("model.layers.0.mlp.down_proj.weight", 5, 0.0, 1.0) == 0.0
    assert S.line_scale_factor("model.layers.4.mlp.down_proj.weight", 5, 0.0, 1.0) == 1.0
    assert S.line_scale_factor("model.layers.2.mlp.down_proj.weight", 5, 0.0, 1.0) == 0.5
    assert S.line_scale_factor("model.embed_tokens.weight", 5, 0.2, 1.0) == 0.2
    assert S.line_scale_factor("lm_head.weight", 5, 0.2, 1.0) == 1.0
    d = S.line_scale({"model.layers.2.x.weight": np.ones(3)}, 5, 0.0, 1.0)
    assert np.allclose(d["model.layers.2.x.weight"], 0.5)


def test_surgery_commands_scan_then_apply(tf_dir, tmp_path):
    from ws.cli import run_line

    sess = Session()
    m = sess.load(str(tf_dir))
    v = rng.normal(size=64).astype(np.float32)
    np.save(tmp_path / "v.npy", v)
    assert run_line(sess, f"remove-direction layers.*.mlp.down_proj --dir {tmp_path / 'v.npy'} --axis out --scan")
    assert not m.staged
    assert run_line(sess, f"remove-direction layers.*.mlp.down_proj --dir {tmp_path / 'v.npy'} --axis out --apply")
    assert len(m.staged.tensors) == 2
    u = v / np.linalg.norm(v)
    for n, arr in m.staged.tensors.items():
        assert np.linalg.norm(u @ arr) < 1e-4
    assert run_line(sess, "commit -m loopfix")
    assert run_line(sess, "laser --types mlp.down_proj --keep 0.25 --apply")
    assert np.linalg.matrix_rank(m.staged.tensors["model.layers.1.mlp.down_proj.weight"], tol=1e-4) == 16
    assert run_line(sess, "discard")
    assert run_line(sess, "pin layers.0.mlp.down_proj[0, 0]")
    assert not run_line(sess, "laser --types mlp.down_proj --keep 0.25 --apply")  # pinned
    assert run_line(sess, "laser --types mlp.down_proj --keep 0.25 --apply --force")
    assert run_line(sess, "discard")


def test_laser_positional_selection(tf_dir):
    """`laser <sel> --keep f --apply` works like remove-direction's positional form and touches only the named matrices."""
    from ws.cli import run_line

    sess = Session()
    m = sess.load(str(tf_dir))
    assert run_line(sess, "laser layers.1.mlp.down_proj --keep 0.5 --apply")
    assert list(m.staged.tensors) == ["model.layers.1.mlp.down_proj.weight"]
    assert np.linalg.matrix_rank(m.staged.tensors["model.layers.1.mlp.down_proj.weight"], tol=1e-4) == 32
    assert run_line(sess, "discard")
    assert run_line(sess, "laser layers.*.mlp.down_proj --keep 0.25 --apply")
    assert len(m.staged.tensors) == 2
    assert run_line(sess, "discard")
    assert not run_line(sess, "laser layers.0.mlp.down_proj --apply")  # --apply needs --keep
    assert not run_line(sess, "laser model.norm --keep 0.5 --apply")  # not a matrix


def test_laser_scan_noise_is_not_movement():
    w = rng.normal(size=(64, 128))
    for c in S.laser_scan("w", w, keeps=(0.5, 0.9)):
        if abs(c.alpha_after - c.alpha_before) < 1e-9:
            assert c.score == 0.0
