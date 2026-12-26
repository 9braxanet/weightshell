"""task-vector make/apply round trip; ExPO alpha=0 is identity; ties/dare/stock on synthetic
models; grow depth/width preserve function on a tiny MLP."""
import numpy as np
import pytest

from ws.ops import extrapolate as X
from ws.ops import write as W
from ws.ops.engineer import grow_width_mlp
from ws.ops.surgery import mlp_forward
from ws.staging import Session

from fixtures import CONFIG, save_dir, transformer_tensors

rng = np.random.default_rng(0)


def test_task_vector_round_trip():
    base = {"a": rng.normal(size=(4, 4)).astype(np.float32), "b": rng.normal(size=(3,)).astype(np.float32), "c": np.ones((2, 2), np.float32)}
    tuned = {"a": base["a"] + 0.5, "b": base["b"] * 2, "c": np.ones((3, 3), np.float32)}
    tau = X.task_vector(base, tuned)
    assert set(tau) == {"a", "b"}  # shape mismatch skipped
    for n in tau:
        assert np.allclose(X.apply_task_vector(base[n], tau[n], 1.0), tuned[n])
        assert np.allclose(X.apply_task_vector(tuned[n], tau[n], -1.0), base[n])
    st = X.task_vector_stats(tau)
    assert st["tensors"] == 2 and st["l2"] > 0


def test_expo_identity_and_scan():
    b = rng.normal(size=(5, 5))
    t = b + 0.1
    assert np.allclose(X.expo(b, t, 0.0), t, atol=1e-6)
    assert np.allclose(X.expo(b, t, 1.0), t + (t - b), atol=1e-6)
    rows = X.expo_scan({"model.layers.0.w": b, "lm_head.weight": b}, {"model.layers.0.w": t, "lm_head.weight": t}, alphas=(0.0, 1.0))
    assert {r.layer for r in rows} == {"layers.0", "lm_head"}
    r0 = [r for r in rows if r.layer == "layers.0"][0]
    assert np.isclose(r0.growth[1.0], 2 * r0.growth[0.0])


def test_merge_methods_on_synthetic_models(tmp_path):
    base_t = transformer_tensors(0)
    sess = Session()
    sess.load(str(save_dir(tmp_path / "base", base_t, CONFIG)), "base")
    for i in (1, 2):
        t = {k: (v + rng.normal(0, 0.02, v.shape)).astype(np.float32) for k, v in base_t.items()}
        sess.load(str(save_dir(tmp_path / f"ft{i}", t, CONFIG)), f"ft{i}")
    sess.use("base")
    m = sess.model
    from ws.cli import run_line

    n = "model.layers.0.mlp.down_proj.weight"
    for method in ("ties", "dare", "stock", "soup"):
        assert run_line(sess, f"merge ft1 ft2 --method {method} --weight 1 --density 0.5"), method
        assert n in m.staged.tensors
        new = m.staged.tensors[n]
        assert new.shape == (64, 128) and not np.array_equal(new, m.get(n))
        if method == "soup":
            expect = (m.get(n) + sess.models["ft1"].get(n) + sess.models["ft2"].get(n)) / 3
            assert np.allclose(new, expect, atol=1e-5)
        assert run_line(sess, "discard")
    assert run_line(sess, "merge ft1 --method linear --weight 0.25")
    expect = 0.75 * m.get(n) + 0.25 * sess.models["ft1"].get(n)
    assert np.allclose(m.staged.tensors[n], expect, atol=1e-6)
    assert run_line(sess, "discard")
    assert run_line(sess, "merge ft1 ft2 --method ties --scan")
    assert not m.staged
    # task vector / extrapolate commands
    assert run_line(sess, "task-vector make base ft1 --name t1")
    assert run_line(sess, "task-vector apply t1 --scale 1.0")
    assert np.allclose(m.staged.tensors[n], sess.models["ft1"].get(n), atol=1e-6)
    assert run_line(sess, "discard")
    assert run_line(sess, "extrapolate base ft1 --alpha 0 --apply")
    assert np.allclose(m.staged.tensors[n], sess.models["ft1"].get(n), atol=1e-6)
    assert run_line(sess, "discard")
    assert run_line(sess, "extrapolate base ft1 --alpha 1 --scan")
    assert not m.staged


def test_grow_width_preserves_function():
    gate = rng.normal(0, 0.3, (32, 16)).astype(np.float32)
    up = rng.normal(0, 0.3, (32, 16)).astype(np.float32)
    down = rng.normal(0, 0.3, (16, 32)).astype(np.float32)
    g2, u2, d2, mapping = grow_width_mlp(gate, up, down, 50, seed=3)
    assert g2.shape == (50, 16) and d2.shape == (16, 50) and mapping.shape == (50,)
    x = rng.normal(size=(100, 16))
    assert np.allclose(mlp_forward(x, gate, up, down), mlp_forward(x, g2, u2, d2), atol=1e-5)


def test_grow_depth_plan_and_command(tf_dir):
    assert X.grow_depth_plan(4, 1, 3, 2) == [0, 1, 1, 2, 2, 3]
    assert X.grow_depth_plan(2, 0, 2, 2) == [0, 1, 0, 1]
    with pytest.raises(W.OpError):
        X.grow_depth_plan(2, 0, 3, 1)
    assert X.rename_layer("model.layers.3.mlp.up_proj.weight", 7) == "model.layers.7.mlp.up_proj.weight"
    from ws.cli import run_line
    from ws.runners.numpy_runner import NumpyRunner

    sess = Session()
    m = sess.load(str(tf_dir))
    r = NumpyRunner(m)
    toks = [1, 2, 3, 4]
    before = r.forward(toks).logits
    assert run_line(sess, "grow depth --copy 1:2 --at 2 --apply")  # duplicate the last block at the end
    assert run_line(sess, "commit -m grow")
    assert m.config["num_hidden_layers"] == 3
    assert "model.layers.2.mlp.down_proj.weight" in m
    assert np.array_equal(m.get("model.layers.2.mlp.down_proj.weight"), m.get("model.layers.1.mlp.down_proj.weight"))
    after = NumpyRunner(m).forward(toks)
    assert len(after.resid) == 4 and after.logits.shape == before.shape
    assert run_line(sess, "undo")
    assert "model.layers.2.mlp.down_proj.weight" not in m
    # width growth through the command, all layers → config updated, function preserved
    assert run_line(sess, "grow width layers.* --to 160 --apply")
    assert run_line(sess, "commit -m wide")
    assert m.config["intermediate_size"] == 160 and m.shape("model.layers.0.mlp.down_proj.weight") == (64, 160)
    assert np.allclose(NumpyRunner(m).forward(toks).logits, before, atol=1e-4)


def test_evolve_merge_helpers():
    b = np.zeros((3, 3))
    o = [np.ones((3, 3)), 2 * np.ones((3, 3))]
    assert np.allclose(X.merge_with_coefficients(b, o, np.array([0.5, 0.25])), 0.5 + 0.5)
    # RNG change with the JAX port: mutate takes a jax PRNG key instead of a NumPy Generator
    from ws.backend import key

    c = X.mutate(np.array([[0.9, 0.9]]), key(0))
    assert c.sum() <= 1.0 + 1e-9 and c.min() >= 0
    assert np.array_equal(c, X.mutate(np.array([[0.9, 0.9]]), key(0)))  # deterministic per key
