import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

Z = stats.norm.ppf(0.975)


def srm(counts):
    return float(stats.chisquare(counts).pvalue)


def smd(x, t):
    a, b = x[t == 1], x[t == 0]
    s = np.sqrt((a.var(axis=0, ddof=1) + b.var(axis=0, ddof=1)) / 2)
    return (a.mean(axis=0) - b.mean(axis=0)) / s


def ate_diff(y, t):
    a, b = y[t == 1], y[t == 0]
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, se, float(2 * stats.norm.sf(abs(d / se)))


def ate_lin(y, t, x):
    """Regression adjustment with centred interactions (Lin 2013), HC1 errors."""
    xc = (x - x.mean(0)) / x.std(0)
    d = np.column_stack([np.ones(len(y)), t, xc, xc * t[:, None]])
    bread = np.linalg.pinv(d.T @ d)
    beta = bread @ d.T @ y
    e = y - d @ beta
    cov = bread @ ((d * (e**2)[:, None]).T @ d) @ bread * len(y) / (len(y) - np.linalg.matrix_rank(d))
    se = np.sqrt(cov[1, 1])
    return beta[1], se, float(2 * stats.norm.sf(abs(beta[1] / se)))


def holm(p):
    order = sorted(p, key=p.get)
    out, prev = {}, 0.0
    for i, k in enumerate(order):
        prev = max(prev, min(1.0, p[k] * (len(order) - i)))
        out[k] = prev
    return out


def aipw_ate(y, t, x, e_model, mu_model, n_folds=5, seed=42):
    """Cross-fitted AIPW for observational data. Propensity clipped at 1%."""
    psi, ehat = np.zeros(len(y)), np.zeros(len(y))
    for tr, te in StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(x, t):
        e = np.clip(e_model().fit(x[tr], t[tr]).predict_proba(x[te])[:, 1], 0.01, 0.99)
        m = [mu_model().fit(x[tr][t[tr] == a], y[tr][t[tr] == a]).predict(x[te]) for a in (0, 1)]
        psi[te] = m[1] - m[0] + t[te] * (y[te] - m[1]) / e - (1 - t[te]) * (y[te] - m[0]) / (1 - e)
        ehat[te] = e
    return psi.mean(), psi.std(ddof=1) / np.sqrt(len(y)), ehat


def ipw_ate(y, t, e):
    """Hajek IPW."""
    w1, w0 = t / e, (1 - t) / (1 - e)
    return (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum()


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def n_per_arm(p0, lift, alpha=0.05, power=0.8):
    p1 = p0 + lift
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pb = (p0 + p1) / 2
    return int(np.ceil((za * np.sqrt(2 * pb * (1 - pb)) + zb * np.sqrt(p0 * (1 - p0) + p1 * (1 - p1))) ** 2 / lift**2))
