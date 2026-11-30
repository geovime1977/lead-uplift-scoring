import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def gbm():
    return HistGradientBoostingRegressor(max_iter=80, learning_rate=0.05, max_leaf_nodes=8,
                                         min_samples_leaf=200, l2_regularization=1.0, random_state=0)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 5, 11)))


def s_learner(x, t, y, xn, base=gbm):
    m = base().fit(np.column_stack([x, t]), y)
    return m.predict(np.column_stack([xn, np.ones(len(xn))])) - m.predict(np.column_stack([xn, np.zeros(len(xn))]))


def t_learner(x, t, y, xn, base=gbm):
    return base().fit(x[t == 1], y[t == 1]).predict(xn) - base().fit(x[t == 0], y[t == 0]).predict(xn)


def x_learner(x, t, y, xn, base=gbm):
    m0, m1 = base().fit(x[t == 0], y[t == 0]), base().fit(x[t == 1], y[t == 1])
    d1 = base().fit(x[t == 1], y[t == 1] - m0.predict(x[t == 1]))
    d0 = base().fit(x[t == 0], m1.predict(x[t == 0]) - y[t == 0])
    e = t.mean()
    return e * d0.predict(xn) + (1 - e) * d1.predict(xn)


def dr_learner(x, t, y, xn, base=gbm, final=ridge, seed=0):
    """Cross-fitted DR pseudo-outcome; propensity is known because t was randomised."""
    e = t.mean()
    fold = np.random.default_rng(seed).integers(0, 3, len(y))
    psi = np.empty(len(y))
    for k in range(3):
        tr, te = fold != k, fold == k
        m0 = base().fit(x[tr & (t == 0)], y[tr & (t == 0)]).predict(x[te])
        m1 = base().fit(x[tr & (t == 1)], y[tr & (t == 1)]).predict(x[te])
        psi[te] = m1 - m0 + t[te] * (y[te] - m1) / e - (1 - t[te]) * (y[te] - m0) / (1 - e)
    return final().fit(x, psi).predict(xn)


def dr_gbm(x, t, y, xn):
    return dr_learner(x, t, y, xn, final=gbm)


LEARNERS = {"S": s_learner, "T": t_learner, "X": x_learner, "DR-ridge": dr_learner, "DR-gbm": dr_gbm}


def qini(score, psi, w=None):
    """Area between the cumulative-gain curve and the random line.

    psi is an unbiased individual effect signal (AIPW), so any ranking can be scored with it.
    """
    w = np.ones(len(psi)) if w is None else w
    o = np.argsort(-score, kind="stable")
    wo, po = w[o], psi[o] * w[o]
    n = wo.sum()
    frac = np.concatenate([[0.0], np.cumsum(wo) / n])
    gain = np.concatenate([[0.0], np.cumsum(po) / n])
    return float(np.trapezoid(gain - frac * gain[-1], frac))


def qini_boot(scores, psi, n_boot=500, seed=42):
    """Paired bootstrap over units: {name: draws}. Models are not refitted."""
    rng = np.random.default_rng(seed)
    n, out = len(psi), {k: np.empty(n_boot) for k in scores}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for k, s in scores.items():
            out[k][b] = qini(s, psi, w)
    return out
