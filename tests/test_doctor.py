"""doctor ranks a planted loop direction, planted super weight and planted dormant units at the top."""
import numpy as np

from ws.ops.doctor import ModelView, doctor
from ws.staging import Session

from fixtures import CONFIG, save_dir, transformer_tensors


def planted(seed=0):
    t = transformer_tensors(seed)
    rng = np.random.default_rng(seed + 100)
    # loop direction: both down projections write the same residual direction u
    u = rng.normal(size=64)
    u /= np.linalg.norm(u)
    for l in (0, 1):
        r = rng.normal(size=128)
        r /= np.linalg.norm(r)
        t[f"model.layers.{l}.mlp.down_proj.weight"] = (t[f"model.layers.{l}.mlp.down_proj.weight"] + 4.0 * np.outer(u, r)).astype(np.float32)
    # super weight
    t["model.layers.0.mlp.down_proj.weight"][5, 17] = 6.0
    # dormant units: 3..12 of layer 1 never fire
    for i in range(3, 13):
        t["model.layers.1.mlp.gate_proj.weight"][i] = 0
        t["model.layers.1.mlp.up_proj.weight"][i] = 0
    return t, u


def _view(t):
    return ModelView(sorted(t), lambda n: t[n], 2)


def test_doctor_ranks_planted_findings():
    t, u = planted()
    findings = doctor(_view(t))
    recipes = [f.recipe for f in findings]
    assert recipes[:3] and set(recipes[:3]) >= {"pin", "remove-direction", "reinit-dormant"}, [(f.recipe, f.confidence, f.site) for f in findings]
    by = {f.recipe: f for f in findings}
    assert "[5,17]" in by["pin"].site
    sd = by["remove-direction"].data["pairs"][0]
    assert abs(float(sd.v @ u)) > 0.95
    assert set(by["reinit-dormant"].data["units"][1].tolist()) == set(range(3, 13))
    for f in findings:
        assert 0 <= f.confidence <= 1 and f.basis


def test_doctor_with_activations_confirms_dormant():
    t, u = planted()
    rng = np.random.default_rng(1)
    mlp = {0: rng.normal(size=(40, 128)), 1: rng.normal(size=(40, 128))}
    mlp[1][:, 3:13] = 0
    resid = {0: rng.normal(size=(40, 64)), 1: rng.normal(size=(40, 64)), 2: rng.normal(size=(40, 64))}
    resid[1][:, 5] = 500.0  # massive activation in the super weight's output channel
    findings = doctor(_view(t), resid=resid, mlp_acts=mlp)
    by = {f.recipe: f for f in findings}
    assert "normalised activation" in by["reinit-dormant"].finding
    assert "confirmed" in by["pin"].finding
    assert "massive" in by and by["massive"].confidence > 0


def test_clean_model_has_low_confidence_findings():
    t = transformer_tensors(3)
    findings = doctor(_view(t))
    assert all(f.confidence < 0.7 for f in findings), [(f.recipe, f.confidence) for f in findings]
    assert "pin" not in {f.recipe for f in findings}


def test_doctor_command(tmp_path):
    from ws.cli import run_line
    import io
    from rich.console import Console
    from ws.render import set_console

    t, _ = planted()
    sess = Session()
    sess.load(str(save_dir(tmp_path / "planted", t, CONFIG)))
    buf = io.StringIO()
    set_console(Console(file=buf, width=200, force_terminal=False, color_system=None, highlight=False))
    try:
        assert run_line(sess, "doctor")
        assert run_line(sess, "explain remove-direction")
    finally:
        set_console(None)
    text = buf.getvalue()
    assert "super-weight" in text and "remove-direction" in text and "dormant" in text and "nothing was written" in text
    assert "Arditi" in text
    assert not sess.model.staged
