import numpy as np
import pytest

from ws.staging import Session, StagingError, commit, diff_rows, discard, redo, stage, stage_delete, staging_summary, undo
from ws.store import open_model

N = "model.layers.0.mlp.down_proj.weight"


def test_stage_diff_commit_undo_redo(tf_dir):
    m = open_model(tf_dir)
    base = m.get(N)
    new = base.at[0, :8].set(0)  # arrays are immutable jax arrays: edit with .at
    stage(m, N, new, "zero row0[:8]")
    assert m.staged
    rows = diff_rows(m)
    assert len(rows) == 1 and rows[0].elements == 8 and rows[0].kind == "changed"
    assert "staged: 8 elements" in staging_summary(m)
    assert np.array_equal(m.current(N), new)
    assert np.array_equal(m.get(N), base)  # committed state untouched
    p = commit(m, "test")
    assert not m.staged
    assert p.stats["elements"] == 8 and p.stats["tensors"] == 1
    assert abs(p.stats["fraction"] - 8 / m.total_params()) < 1e-12
    assert p.commands == ["zero row0[:8]"]
    assert np.array_equal(m.get(N), new)
    assert m.history == [p]
    undo(m)
    assert np.array_equal(m.get(N), base)
    assert m.history == [] and m.redo == [p]
    with pytest.raises(StagingError):
        undo(m)
    redo(m)
    assert np.array_equal(m.get(N), new)
    with pytest.raises(StagingError):
        redo(m)


def test_commit_clears_redo_and_noop(tf_dir):
    m = open_model(tf_dir)
    stage(m, N, m.get(N) * 2, "scale 2")
    commit(m)
    undo(m)
    assert m.redo
    stage(m, N, m.get(N) + 1, "add 1")
    commit(m)
    assert m.redo == []
    stage(m, N, m.get(N).copy(), "noop")
    with pytest.raises(StagingError):
        commit(m)
    assert not m.staged


def test_discard(tf_dir):
    m = open_model(tf_dir)
    stage(m, N, m.get(N) * 0, "zero")
    assert discard(m) == 1
    assert not m.staged
    assert m.get(N).any()


def test_structural_edits_undo(tf_dir):
    m = open_model(tf_dir)
    stage(m, "extra.weight", np.eye(4, dtype=np.float32), "new")
    stage_delete(m, "model.norm.weight", "delete")
    stage(m, N, np.zeros((64, 130), dtype=np.float32), "resize")
    p = commit(m, "structure")
    assert "extra.weight" in m and "model.norm.weight" not in m and m.shape(N) == (64, 130)
    kinds = {t.kind for t in p.tensors.values()}
    assert kinds == {"replace"}
    undo(m)
    assert "extra.weight" not in m and "model.norm.weight" in m and m.shape(N) == (64, 128)
    redo(m)
    assert "extra.weight" in m and m.shape(N) == (64, 130)


def test_snapshot_rollback(tf_dir):
    sess = Session()
    m = sess.load(str(tf_dir))
    base = m.get(N).copy()
    sess.snapshot("clean")
    stage(m, N, base * 3, "x3")
    commit(m, "first")
    sess.snapshot("after1")
    stage(m, N, base * 5, "x5")
    commit(m, "second")
    assert len(m.history) == 2
    sess.rollback("after1")
    assert len(m.history) == 1 and np.array_equal(m.get(N), base * 3)
    sess.rollback("clean")
    assert m.history == [] and np.array_equal(m.get(N), base)
    with pytest.raises(StagingError):
        sess.rollback("missing")
    stage(m, N, base * 2, "x2")
    with pytest.raises(StagingError):
        sess.snapshot("dirty")


def test_dtype_cast_on_commit(tmp_path):
    from ws.store import write_safetensors

    x = np.random.default_rng(1).normal(size=(4, 4)).astype(np.float32)
    write_safetensors(tmp_path / "h.safetensors", {"w": (x, "F16")})
    m = open_model(tmp_path / "h.safetensors")
    stage(m, "w", m.get("w").astype(np.float32) * 1.001, "scale")
    commit(m)
    assert m.get("w").dtype == np.float16
    undo(m)
    assert np.array_equal(m.get("w"), x.astype(np.float16))


def test_session_models(tf_dir, mlp_paths):
    sess = Session()
    a = sess.load(str(tf_dir))
    b = sess.load(str(mlp_paths["npz"]))
    assert sess.current_name == b.name
    assert sess.use(a.name) is a
    c = sess.load(str(tf_dir))
    assert c.name != a.name
    with pytest.raises(StagingError):
        sess.use("nope")


def test_config_changes_travel_with_patches(tf_dir, tmp_path):
    from ws.patch import Patch, stage_patch

    m = open_model(tf_dir)
    m.config["num_hidden_layers"] = 7
    m.metadata["weightshell.loop"] = '{"start": 0, "end": 2, "k": 3}'
    p = commit(m, "config only")
    assert p.tensors == {} and p.config_changes == {"num_hidden_layers": [2, 7]}
    assert p.metadata_changes == {"weightshell.loop": [None, '{"start": 0, "end": 2, "k": 3}']}
    undo(m)
    assert m.config["num_hidden_layers"] == 2 and "weightshell.loop" not in m.metadata
    redo(m)
    assert m.config["num_hidden_layers"] == 7
    p.export(tmp_path / "cfg.wsp")
    other = open_model(tf_dir)
    rep = stage_patch(other, Patch.load(tmp_path / "cfg.wsp"))
    assert rep.clean and other.config["num_hidden_layers"] == 7
    commit(other)
    assert other.history[-1].config_changes == {"num_hidden_layers": [2, 7]}


def test_snapshot_does_not_promote_pending_config(tf_dir):
    """A pending `config set` must survive snapshot/rollback as *pending*, not become committed silently."""
    from ws.staging import pending_config_changes

    sess = Session()
    m = sess.load(str(tf_dir))
    sess.snapshot("clean")
    m.config["num_hidden_layers"] = 9
    assert pending_config_changes(m)[0] == {"num_hidden_layers": [2, 9]}
    with pytest.raises(StagingError):
        sess.snapshot("dirty")  # pending config edits count as a staged edit
    s = m.take_snapshot()  # internal: what `check --before` / evolve merge use
    m.restore_snapshot(s)
    assert m.config["num_hidden_layers"] == 9
    assert pending_config_changes(m)[0] == {"num_hidden_layers": [2, 9]}  # still pending
    assert m.config_committed["num_hidden_layers"] == 2
    sess.rollback("clean")
    assert m.config["num_hidden_layers"] == 2 and not any(pending_config_changes(m))
