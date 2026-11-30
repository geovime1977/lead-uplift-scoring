import numpy as np
import pytest

from leaduplift import causal, politica, uplift


@pytest.fixture
def rct():
    r = np.random.default_rng(1)
    n = 12000
    x = r.normal(size=(n, 3))
    t = r.integers(0, 2, n)
    tau = 1.0 + x[:, 0]
    y = x[:, 1] + tau * t + r.normal(size=n)
    return x, t, y, tau


def test_ate_and_adjustment(rct):
    x, t, y, tau = rct
    d, se, _ = causal.ate_diff(y, t)
    dl, sel, _ = causal.ate_lin(y, t, x)
    assert abs(d - 1) < 4 * se and abs(dl - 1) < 4 * sel
    assert sel < se


@pytest.mark.parametrize("name", list(uplift.LEARNERS))
def test_learners_recover_heterogeneity(rct, name):
    x, t, y, tau = rct
    h = uplift.LEARNERS[name](x[:8000], t[:8000], y[:8000], x[8000:])
    assert np.corrcoef(h, tau[8000:])[0, 1] > 0.8


def test_aipw_removes_confounding():
    r = np.random.default_rng(2)
    n = 20000
    x = r.normal(size=(n, 2))
    t = (r.uniform(size=n) < 1 / (1 + np.exp(-x[:, 0]))).astype(int)
    y = 2 * x[:, 0] + 0.5 * t + r.normal(size=n)
    naive = causal.ate_diff(y, t)[0]
    est, se, _ = causal.aipw_ate(y, t, x, causal.logit, uplift.ridge)
    assert naive > 1.5 and abs(est - 0.5) < 4 * se


def test_qini_order_and_weights():
    psi = np.array([4.0, 3, 2, 1])
    assert uplift.qini(psi, psi) > 0 > uplift.qini(-psi, psi)
    s = np.array([3.0, 2, 1, 0])
    dup = uplift.qini(np.repeat(s, 2), np.repeat(psi, 2))
    assert uplift.qini(s, psi, np.full(4, 2.0)) == pytest.approx(uplift.qini(s, psi))
    assert dup > 0


def test_allocate_constraints_and_optimum():
    v = np.array([[5.0, 1], [4, 3], [-1, -1], [2, 2]])
    a = politica.allocate(v, np.array([1.0, 1.0]), np.array([1, 2]), 2.0)
    assert (a == 1).sum() <= 1 and (a > 0).sum() <= 2 and a[2] == 0
    assert a.tolist() == [1, 2, 0, 0]


def test_policy_value_uses_only_chosen_arm():
    psi = np.array([[1.0, 100], [3.0, 100]])
    m, *_ = politica.policy_value(np.array([1, 0]), psi, 1.0, np.array([0.5, 0]))
    assert m == pytest.approx(0.25)


def test_holm_monotone():
    h = causal.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert h == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
