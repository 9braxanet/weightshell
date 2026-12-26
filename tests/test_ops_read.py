import numpy as np

from ws.ops import read as R
from ws.ops.heads import circuit_stats, head_table, ov_circuit, qk_circuit, slice_head
from ws.render.heat import downsample, heatmap
from ws.render.hist import histogram
from ws.store import open_model
from ws.address import head_geometry


def test_info_and_stats():
    x = np.array([[0.0, 1.0, -2.0], [np.nan, np.inf, 3.0]])
    d = R.info(x)
    assert d["zeros"] == 1 and d["nan"] == 1 and d["inf"] == 1
    assert d["min"] == -2.0 and d["max"] == 3.0
    s = R.stats(np.ones((4, 4)))
    assert s["norm"] == 4.0 and s["sparsity"] == 0.0
    g = np.random.default_rng(0).normal(size=100000)
    assert abs(R.kurtosis(g)) < 0.1
    rows = R.stats_by(np.arange(12.0).reshape(3, 4), "row")
    assert len(rows) == 3 and rows[0]["mean"] == 1.5
    cols = R.stats_by(np.arange(12.0).reshape(3, 4), "col")
    assert len(cols) == 4 and cols[0]["mean"] == 4.0


def test_top():
    x = np.array([[1.0, -5.0], [3.0, 0.5]])
    assert R.top(x, 2, "abs") == [((0, 1), -5.0), ((1, 0), 3.0)]
    assert R.top(x, 1, "value")[0] == ((1, 0), 3.0)
    assert R.top(x, 1, "rownorm")[0][0] == (0,)
    assert R.top(x, 1, "colnorm")[0][0] == (1,)


def test_outliers():
    x = np.random.default_rng(0).normal(size=(32, 64)) * 0.01
    x[:, 7] *= 500
    d = R.outliers(x, k=20)
    assert [c[0] for c in d["channels"]] == [7]
    assert d["kind"] == "column"


def test_rank_and_compare():
    u = np.linalg.qr(np.random.default_rng(0).normal(size=(50, 50)))[0]
    w = u[:, :5] @ np.diag([5, 4, 3, 2, 1]) @ u[:5, :]
    r = R.rank(w, 0.99)
    assert r["rank_at_energy"] == 5 and r["effective_rank"] < 5.01
    c = R.compare_tensor(w, w * 2)
    assert abs(c["rel_change"] - 1.0) < 1e-9 and abs(c["cosine"] - 1.0) < 1e-12 and c["changed_fraction"] > 0.9
    assert R.layer_of("model.layers.15.mlp.down_proj.weight") == "layers.15"
    assert R.layer_number("lm_head.weight") is None


def test_heads(tf_dir):
    m = open_model(tf_dir)
    p = "model.layers.0.self_attn."
    q, k, v, o = (m.get(p + f"{n}_proj.weight") for n in "qkvo")
    g, rows = head_table(q, k, v, o, m.config)
    assert g.n_heads == 4 and g.n_kv == 2 and g.head_dim == 16
    assert [r["kv"] for r in rows] == [0, 0, 1, 1]
    hs = slice_head(q, k, v, o, 2, g)
    assert hs.q.shape == (16, 64) and hs.o.shape == (64, 16)
    assert qk_circuit(hs).shape == (64, 64) and ov_circuit(hs).shape == (64, 64)
    assert np.isclose(rows[2]["qk"], np.linalg.norm(qk_circuit(hs)))
    c = circuit_stats(ov_circuit(hs))
    assert c["shape"] == (64, 64)
    # head_dim inferred from shapes when absent
    cfg = {k_: v_ for k_, v_ in m.config.items() if k_ != "head_dim"}
    assert head_geometry(cfg, q.shape, k.shape).head_dim == 16


def test_renderers():
    x = np.random.default_rng(0).normal(size=(100, 200))
    grid, rs, cs = downsample(x, 10, 20)
    assert grid.shape == (10, 20) and rs[1] == 10 and cs[1] == 10
    t = heatmap(x, rows=4, cols=8, title="t")
    assert "block mean" in t.plain
    h = histogram(x, bins=5, log=True)
    assert h.count("│") == 10 and "log10" in h
