import numpy as np
import pytest

from ws.ops import engineer as E
from ws.ops import write as W

rng = np.random.default_rng(0)


def test_set_scale_add_zero_noise_clip():
    x = rng.normal(size=(4, 6)).astype(np.float32)
    assert np.all(W.set_value(x, 2.0) == 2.0)
    assert np.allclose(W.set_value(x, "x * 2"), x * 2)
    assert np.allclose(W.set_value(x, "np.clip(x, -0.1, 0.1)"), np.clip(x, -0.1, 0.1))
    with pytest.raises(W.OpError):
        W.set_value(x, "np.zeros(3)")
    assert np.allclose(W.scale(x, 0.5), x * 0.5)
    assert np.allclose(W.add(x, 1.0), x + 1)
    assert np.allclose(W.add(x, x), 2 * x)
    assert not W.zero(x).any()
    n = W.noise(x, 0.1, seed=3)
    assert n.shape == x.shape and not np.allclose(n, x)
    assert np.array_equal(W.noise(x, 0.1, seed=3), n)
    assert W.clip(x, -0.1, 0.1).max() <= 0.1
    # never in place
    y = x.copy()
    W.scale(x, 3.0)
    W.zero(x)
    assert np.array_equal(x, y)


def test_project_out_removes_direction():
    w = rng.normal(size=(64, 128))
    v = rng.normal(size=128)
    out = W.project_out(w, v, "in")
    assert np.linalg.norm(out @ (v / np.linalg.norm(v))) < 1e-5
    assert np.linalg.norm(out) < np.linalg.norm(w)
    u = rng.normal(size=64)
    out2 = W.project_out(w, u, "out")
    assert np.linalg.norm((u / np.linalg.norm(u)) @ out2) < 1e-5
    # pca directions: after removal the energy along them is ~0 and the matrix loses the top singular value
    dirs = W.principal_directions(w, 2, "in")
    out3 = W.project_out_many(w, dirs, "in")
    assert all(W.energy_along(out3, d, "in") < 1e-10 for d in dirs)
    s_before, s_after = np.linalg.svd(w, compute_uv=False), np.linalg.svd(out3, compute_uv=False)
    assert np.isclose(s_after[0], s_before[2], atol=1e-4)
    assert W.infer_axis((64, 128), 128) == "in" and W.infer_axis((64, 128), 64) == "out"
    with pytest.raises(W.OpError):
        W.infer_axis((64, 64), 64)
    with pytest.raises(W.OpError):
        W.project_out(w, np.ones(5), "in")


def test_lowrank_has_requested_rank():
    w = rng.normal(size=(40, 60))
    lr = W.lowrank(w, 7)
    assert np.linalg.matrix_rank(lr, tol=1e-4) == 7
    s = np.linalg.svd(w, compute_uv=False)
    assert np.isclose(np.linalg.norm(w - lr) ** 2, np.sum(s[7:] ** 2), rtol=1e-4)
    assert np.linalg.matrix_rank(W.lowrank(w, 1000)) == 40


def test_graft_and_resize_shapes():
    a = rng.normal(size=(8, 8)).astype(np.float32)
    b = rng.normal(size=(8, 8)).astype(np.float32)
    assert np.array_equal(W.graft(a, b), a)
    c = rng.normal(size=(6, 10)).astype(np.float32)
    with pytest.raises(W.OpError):
        W.graft(c, b)
    g = W.graft(c, b, allow_resize=True)
    assert g.shape == (8, 8) and np.array_equal(g[:6, :8], c[:, :8]) and np.all(g[6:] == 0)
    r = E.resize(a, (10, 4), pad=-1.0)
    assert r.shape == (10, 4) and np.all(r[8:] == -1) and np.array_equal(r[:8], a[:, :4])
    assert E.parse_shape("64x128") == (64, 128) and E.parse_shape("(3, 4)") == (3, 4)
    with pytest.raises(W.OpError):
        E.resize(a, (2, 2, 2))


def test_merge_methods():
    base = rng.normal(size=(30, 30))
    b1 = base + rng.normal(size=(30, 30)) * 0.1
    b2 = base + rng.normal(size=(30, 30)) * 0.1
    assert np.allclose(W.merge_linear(base, b1, 0.0), base, atol=1e-6)
    assert np.allclose(W.merge_linear(base, b1, 1.0), b1, atol=1e-6)
    assert np.allclose(W.merge_linear(base, b1, 0.5), (base + b1) / 2, atol=1e-6)
    t = W.ties_merge(base, [b1, b2], weight=1.0, density=0.2)
    changed = np.count_nonzero(t - base.astype(np.float32))
    assert 0 < changed <= 0.4 * base.size  # at most the union of two 20% trims
    assert np.allclose(W.ties_merge(base, [b1], 1.0, 1.0), b1, atol=1e-5)  # density 1, one model → b1
    conf = W.ties_conflicts(base, [b1, b2], 0.5)
    assert 0 <= conf["conflict_fraction"] <= 1
    d = W.dare_merge(base, [b1], 1.0, drop=0.5, seed=0)
    kept = np.count_nonzero(d - base.astype(np.float32))
    assert 0.3 * base.size < kept < 0.7 * base.size
    s = W.stock_merge(base, [b1, b2])
    assert s.shape == base.shape
    with pytest.raises(W.OpError):
        W.stock_merge(base, [b1])
    assert np.allclose(W.soup_merge([base, b1, b2]), (base + b1 + b2) / 3, atol=1e-5)


def test_quantize_roundtrip():
    w = rng.normal(size=(16, 100)).astype(np.float32)
    q, s = W.quantize(w, 8, 32)
    assert q.dtype == np.int8 and q.shape == w.shape and s.shape == (16, 4)
    deq = W.dequantize(q, s, 32)
    assert np.linalg.norm(deq - w) / np.linalg.norm(w) < 0.02
    q4, s4 = W.quantize(w, 4, 32)
    assert q4.max() <= 7 and q4.min() >= -7
    assert np.linalg.norm(W.dequantize(q4, s4, 32) - w) / np.linalg.norm(w) < 0.2


def test_lora_and_width():
    A, B = E.lora_init((64, 128), 4)
    assert A.shape == (4, 128) and B.shape == (64, 4) and not B.any()
    w = rng.normal(size=(64, 128)).astype(np.float32)
    assert np.allclose(E.lora_merge(w, A, B), w)
    B2 = rng.normal(size=(64, 4)).astype(np.float32)
    assert np.allclose(E.lora_merge(w, A, B2, alpha=8), w + 2 * (B2 @ A), atol=1e-5)
    gate = rng.normal(size=(16, 8)).astype(np.float32)
    up = rng.normal(size=(16, 8)).astype(np.float32)
    down = rng.normal(size=(8, 16)).astype(np.float32)
    g2, u2, d2, mapping = E.grow_width_mlp(gate, up, down, 24)
    assert g2.shape == (24, 8) and d2.shape == (8, 24)
    x = rng.normal(size=(5, 8))

    def mlp(g, u, d):
        h = g @ x.T
        return (d @ ((h / (1 + np.exp(-h))) * (u @ x.T))).T

    assert np.allclose(mlp(gate, up, down), mlp(g2, u2, d2), atol=1e-4)


def test_new_tensor_and_config():
    assert E.new_tensor((3, 3), "identity").trace() == 3
    assert E.new_tensor((2, 5), "normal", seed=1).std() > 0
    cfg = E.config_set({"a": 1}, "b.c", 2)
    assert cfg == {"a": 1, "b": {"c": 2}}
    assert E.config_get(cfg, "b.c") == 2
    assert E.parse_config_value("3") == 3 and E.parse_config_value("abc") == "abc" and E.parse_config_value("[1,2]") == [1, 2]
    assert E.parse_layer_range("10:14") == (10, 14) and E.parse_layer_range("3") == (3, 4)
