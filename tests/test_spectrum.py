import numpy as np
import pytest

from ws.ops.spectrum import alpha_of, fit_power_law, spectrum, verdict_for

rng = np.random.default_rng(42)


def pareto(alpha, n, xmin=1.0):
    u = rng.random(n)
    return xmin * (1 - u) ** (-1.0 / (alpha - 1))


@pytest.mark.parametrize("alpha", [2.5, 3.5, 5.0])
def test_fit_recovers_alpha_on_samples(alpha):
    f = fit_power_law(pareto(alpha, 2000))
    assert abs(f.alpha - alpha) < 0.3, f


@pytest.mark.parametrize("alpha", [1.6, 3.0, 7.0])
def test_alpha_from_matrix_with_power_law_esd(alpha):
    n, m = 400, 600
    lam = pareto(alpha, n)  # eigenvalues of WᵀW follow a power law with exponent alpha
    sv = np.sqrt(lam)
    u = np.linalg.qr(rng.normal(size=(m, n)))[0]
    v = np.linalg.qr(rng.normal(size=(n, n)))[0]
    w = (u * sv) @ v.T
    f = alpha_of(w)
    assert abs(f.alpha - alpha) < 0.5, f
    band, _ = verdict_for(alpha)
    assert f.band == band


def test_bands_and_small_inputs():
    assert verdict_for(1.5)[0] == "over-correlated"
    assert verdict_for(3.0)[0] == "healthy"
    assert verdict_for(8.0)[0] == "under-trained"
    f = fit_power_law(np.ones(3))
    assert f.band == "undetermined"
    sp = spectrum(rng.normal(size=(20, 30)), fit=True)
    assert sp["n"] == 20 and "fit" in sp
