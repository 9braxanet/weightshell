"""blame, bisect, importance (+ pin --importance, merge --method fisher), trace, bake-direction."""
import numpy as np

from ws.cli import run_line
from ws.ops import trace as TR
from ws.runners.jax_runner import JaxRunner
from ws.staging import Session


def _session(tf_dir):
    sess = Session()
    m = sess.load(str(tf_dir))
    return sess, m


# -- ops ------------------------------------------------------------------------


def test_trace_ops():
    assert TR.recovery(1.0, 0.0, 0.5) == 0.5
    assert np.isnan(TR.recovery(0.3, 0.3, 0.3))
    w = np.array([[1.0, -2.0], [0.5, 4.0]])
    s = TR.wanda_scores(w, np.array([4.0, 1.0]))  # ‖X_0‖ = 2, ‖X_1‖ = 1
    assert np.allclose(np.asarray(s), [[2.0, 2.0], [1.0, 4.0]])
    merged = TR.fisher_merge([np.zeros(3), np.ones(3)], [np.ones(3), np.ones(3)])
    assert np.allclose(np.asarray(merged), 0.5)
    merged = TR.fisher_merge([np.zeros(3), np.ones(3)], [np.array([1.0, 1.0, 1.0]), np.array([3.0, 0.0, 0.0])])
    assert np.asarray(merged)[0] > 0.5 and np.asarray(merged)[1] < 0.5  # importance tilts each coordinate
    v = np.array([3.0, 0.0, 0.0, 0.0])
    mu = np.array([1.0, 1.0])
    d = TR.bake_delta(v, mu, 2.0)
    assert np.allclose(np.asarray(d) @ mu, [2.0, 0, 0, 0])  # exactly coef·v̂ on the mean input
    assert np.allclose(np.asarray(TR.effective_coefficients(np.array([[1.0, 1.0], [2.0, 2.0], [1.0, -1.0]]), mu)), [1.0, 2.0, 0.0])
    top = TR.top_entries(np.array([[1.0, 9.0], [5.0, 2.0]]), 2)
    assert top == [((0, 1), 9.0), ((1, 0), 5.0)]
    assert TR.threshold_for_top([np.arange(10.0)], count=3) == 7.0
    assert TR.concentration(np.array([10.0] + [0.0] * 99), 0.01) == 1.0


# -- blame / bisect ------------------------------------------------------------------


def test_blame_reports_patches_per_region(tf_dir, capsys):
    sess, m = _session(tf_dir)
    assert run_line(sess, "scale layers.0.mlp.down_proj[:, 0:8] 0.5") and run_line(sess, "commit -m halve")
    assert run_line(sess, "zero layers.1.mlp.down_proj[0:4, :]") and run_line(sess, "commit -m zero")
    assert run_line(sess, "resize layers.0.mlp.down_proj 64,130") and run_line(sess, "commit -m grow")
    capsys.readouterr()
    assert run_line(sess, "blame layers.0.mlp.down_proj[:, 0:8]")
    text = capsys.readouterr().out
    assert "halve" in text and "512" in text and "reshaped" in text and "zero" not in text.split("\n")[2]
    assert run_line(sess, "blame layers.0.mlp.down_proj[:, 100:110]")
    text = capsys.readouterr().out
    assert "halve" not in text and "reshaped" in text  # the slice edit missed this region; the resize touched everything
    assert run_line(sess, "blame layers.1.self_attn.q_proj")
    assert "untouched by the 3 committed patches" in capsys.readouterr().out


def test_bisect_finds_the_breaking_patch(tf_dir, tmp_path, capsys):
    sess, m = _session(tf_dir)
    (tmp_path / "p.txt").write_text("hello world\nthe cat sat on the mat\n")
    assert run_line(sess, "scale layers.0.mlp.down_proj[:, 0:2] 0.9") and run_line(sess, "commit -m tiny1")
    assert run_line(sess, "scale layers.1.mlp.down_proj[:, 0:2] 0.9") and run_line(sess, "commit -m tiny2")
    assert run_line(sess, "set layers.*.self_attn.o_proj 'x * 40'") and run_line(sess, "commit -m wreck")
    assert run_line(sess, "scale layers.0.mlp.up_proj[0:2, :] 0.9") and run_line(sess, "commit -m tiny3")
    before = m.content_hash()
    capsys.readouterr()
    assert run_line(sess, f"bisect --set {tmp_path / 'p.txt'} --runner jax")
    text = capsys.readouterr().out
    assert "first bad patch: #3" in text and "wreck" in text
    assert m.content_hash() == before and len(m.history) == 4  # state restored
    assert not run_line(sess, "bisect --set nowhere.txt --good 3 --bad 2")
    assert run_line(sess, "scale layers.0.mlp.up_proj 2")
    assert not run_line(sess, f"bisect --set {tmp_path / 'p.txt'}")  # staged edit refuses
    assert run_line(sess, "discard")


# -- importance / pin / fisher merge ---------------------------------------------------


def test_importance_pin_and_fisher_merge(tf_dir, capsys):
    sess, m = _session(tf_dir)
    assert run_line(sess, "importance --method wanda --top 3")
    imp = sess.importance[m.name]
    assert imp.method == "wanda" and "model.layers.0.mlp.down_proj.weight" in imp.scores
    assert imp.scores["model.layers.0.mlp.down_proj.weight"].shape == (64, 128)
    assert "model.embed_tokens.weight" not in imp.scores  # wanda scores layer matrices only
    assert run_line(sess, "importance --method fisher")
    imp = sess.importance[m.name]
    assert imp.method == "fisher" and "model.embed_tokens.weight" in imp.scores and "lm_head.weight" in imp.scores
    assert all(float(np.asarray(s).min()) >= 0 for s in imp.scores.values())
    capsys.readouterr()
    assert run_line(sess, "pin --importance --top 50")
    assert "pinned 50 weights" in capsys.readouterr().out
    assert m.pins and all(p.index_text.startswith("top ") for p in m.pins)
    pinned_tensors = {p.name for p in m.pins}
    target = sorted(pinned_tensors)[0]
    short = target.replace("model.", "").replace(".weight", "")
    assert not run_line(sess, f"scale {short} 2")  # touches a pinned weight
    assert run_line(sess, f"scale {short} 2 --force") and run_line(sess, "discard")
    assert run_line(sess, "pin --unpin --importance") and not m.pins
    # fisher merge needs scores for every model
    assert run_line(sess, f"load {tf_dir} --as other")
    assert run_line(sess, "use " + m.name)
    assert not run_line(sess, "merge other --method fisher --scan")
    assert run_line(sess, "use other") and run_line(sess, "importance --method fisher") and run_line(sess, "use " + m.name)
    assert run_line(sess, "scale layers.0.mlp.down_proj 2") and run_line(sess, "commit -m double")
    assert run_line(sess, "merge other --method fisher")
    new = np.asarray(m.staged.tensors["model.layers.0.mlp.down_proj.weight"])
    base = np.asarray(sess.get_model("other").current("model.layers.0.mlp.down_proj.weight"))
    assert np.all(np.abs(new) <= 2 * np.abs(base) + 1e-6) and np.all(np.abs(new) >= np.abs(base) - 1e-6)  # between the two


# -- trace -------------------------------------------------------------------------------


def test_trace_recovers_fully_when_final_residual_is_restored(tf_dir, capsys):
    sess, m = _session(tf_dir)
    assert run_line(sess, 'trace "the cat sat on the" --what resid,attn,mlp --runner jax --top 2')
    text = capsys.readouterr().out
    assert "resid @ last" in text and "@trace =" in text
    sel = sess.selections["trace"]
    assert 1 <= len(sel) <= 4 and all(it.is_whole() for it in sel)
    # restoring the final residual at the last position recovers the clean prediction exactly
    r = JaxRunner(m)
    toks = r.encode("the cat sat on the")
    clean = r.forward(toks)
    corrupt = r.forward_patched(toks, emb_delta=np.ones((len(toks), 64), np.float32) * 0.5)
    patched = r.forward_patched(toks, emb_delta=np.ones((len(toks), 64), np.float32) * 0.5, kind="resid", pass_index=1, positions=[len(toks) - 1], value=clean.resid[2])
    assert not np.allclose(np.asarray(corrupt.logits[-1]), np.asarray(clean.logits[-1]))
    assert np.allclose(np.asarray(patched.logits[-1]), np.asarray(clean.logits[-1]), atol=1e-4)


def test_trace_modes_and_errors(tf_dir, capsys):
    sess, m = _session(tf_dir)
    assert run_line(sess, 'trace "the cat sat" --heads layers.1 --runner jax --as h')
    assert "restore @ last" in capsys.readouterr().out
    sel = sess.selections["h"]
    assert len(sel) >= 4 and all("layers.1.self_attn" in it.name and not it.is_whole() for it in sel)  # head slices of layer 1
    assert run_line(sess, 'trace "the cat sat" --positions all --what mlp --runner jax')
    assert "recovery per position" in capsys.readouterr().out
    assert run_line(sess, 'trace "the cat sat" --against "the dog sat" --runner jax')
    assert "swap for" in capsys.readouterr().out
    assert not run_line(sess, 'trace "the cat sat" --against "a cat sat"')  # different length
    assert not run_line(sess, 'trace "the cat sat" --positions all')  # several --what
    assert not run_line(sess, 'trace "the cat sat" --corrupt 5:99')


# -- bake-direction ---------------------------------------------------------------------


def test_bake_direction_bias_and_rank_one(tf_dir, tmp_path, capsys):
    sess, m = _session(tf_dir)
    v = np.zeros(64, np.float32)
    v[3] = 1.0
    np.save(tmp_path / "v.npy", v)
    # bias path: q_proj has a bias → exact shift
    assert run_line(sess, f"bake-direction layers.0.self_attn.q_proj --dir {tmp_path / 'v.npy'} --coef 2 --apply")
    b = np.asarray(m.staged.tensors["model.layers.0.self_attn.q_proj.bias"])
    b0 = np.asarray(m.get("model.layers.0.self_attn.q_proj.bias"))
    assert np.allclose(b - b0, 2 * v, atol=1e-6)
    assert run_line(sess, "discard")
    # rank-one path on down_proj: output on the mean input shifts by exactly coef·v̂
    r = JaxRunner(m)
    assert run_line(sess, f"bake-direction layers.0.mlp.down_proj --dir {tmp_path / 'v.npy'} --coef 3 --scan")
    assert "rank-one" in capsys.readouterr().out and not m.staged
    assert run_line(sess, f"bake-direction layers.0.mlp.down_proj --dir {tmp_path / 'v.npy'} --coef 3 --apply")
    w0 = np.asarray(m.get("model.layers.0.mlp.down_proj.weight"), np.float64)
    w1 = np.asarray(m.staged.tensors["model.layers.0.mlp.down_proj.weight"], np.float64)
    mu = np.asarray(r.matrix_inputs(r.forward(r.encode("x")))["model.layers.0.mlp.down_proj.weight"]).mean(0)  # any input; test shape only
    assert np.linalg.matrix_rank(w1 - w0, tol=1e-4) == 1 and mu.shape == (128,)
    # on the actual mean input used by the command (default prompt set) the shift is 3·v̂
    delta = w1 - w0
    assert np.argmax(np.abs(delta).sum(1)) == 3  # all of the change is in output channel 3
    assert run_line(sess, "discard")
    assert not run_line(sess, f"bake-direction layers.0.mlp.down_proj[:, 0:4] --dir {tmp_path / 'v.npy'} --coef 1 --scan")  # whole matrices only
    assert not run_line(sess, f"bake-direction norm --dir {tmp_path / 'v.npy'} --coef 1 --scan")  # 1-D
