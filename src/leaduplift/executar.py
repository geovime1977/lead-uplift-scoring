import json

import numpy as np
from sklearn.model_selection import StratifiedKFold

from leaduplift import causal, dados, politica, uplift

MARGIN = 0.40            # assumption
COST = np.array([0.10, 0.10])  # assumption, per contact
CAP_ARM, CAP_TOTAL = 0.25, 0.40  # assumption, share of leads
SEED = 42


def qini_table(scores, psi):
    draws = uplift.qini_boot(scores, psi)
    out = {}
    for k, s in scores.items():
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        dif = draws[k] - draws["propensity"]
        out[k] = dict(qini=uplift.qini(s, psi), lo=lo, hi=hi,
                      vs_prop=uplift.qini(s, psi) - uplift.qini(scores["propensity"], psi),
                      vs_lo=np.percentile(dif, 2.5), vs_hi=np.percentile(dif, 97.5))
    return out


def observational_exercise(df, x, rng):
    """Hide the randomisation: build a targeted sample from the RCT, then try to recover the RCT answer."""
    use = df["arm"].isin([0, 2]).to_numpy()
    d, xx = df[use], x[use]
    t = (d["arm"] == 2).astype(int).to_numpy()
    y = d["visit"].to_numpy(float)
    # keep probability depends on covariates that drive visits: marketers email recent web women's buyers
    z = -0.2 * (d["recency"] - 6) + 1.0 * d["womens"] - 0.5 + 0.5 * (d["channel"] == "Web")
    p = 1 / (1 + np.exp(-z.to_numpy(float)))
    keep = rng.uniform(size=len(d)) < np.where(t == 1, p, 1 - p)
    ys, ts, xs = y[keep], t[keep], xx[keep]
    # treated kept with p and controls with 1-p: overall keep rate is 0.5 at every x, so the RCT effect is still the target
    ys, ts, xs = y[keep], t[keep], xx[keep]
    # selection mixes covariates towards overlap weights, so benchmark = RCT reweighted to the kept sample
    w = (0.5 * p + 0.5 * (1 - p))
    assert np.allclose(w, 0.5)  # keep rate is constant over x, so the ATE target is unchanged
    naive = causal.ate_diff(ys, ts)
    est, se, e = causal.aipw_ate(ys, ts, xs, causal.logit, uplift.gbm)
    drop = {"recency", "womens", "mens", "history", "newbie"}
    names = list(dados.features(df).columns)
    blind = [i for i in range(xs.shape[1]) if names[i] not in drop]
    e2, s2, _ = causal.aipw_ate(ys, ts, xs[:, blind], causal.logit, uplift.gbm)
    r = causal.ate_diff(y, t)
    return dict(n=int(keep.sum()), rct=r[:2], naive=naive[:2], ipw=causal.ipw_ate(ys, ts, e),
                aipw=(est, se), aipw_missing_confounders=(e2, s2),
                overlap=[float(np.quantile(e, q)) for q in (0.01, 0.5, 0.99)])


def main():
    df = dados.load()
    fx = dados.features(df)
    x, arm, n = fx.to_numpy(), df["arm"].to_numpy(), len(df)
    visit, spend = df["visit"].to_numpy(float), df["spend"].to_numpy(float)
    res = dict(n=n, arms=np.bincount(arm).tolist(), dup=int(df.duplicated().sum()))

    res["srm_p"] = causal.srm(np.bincount(arm))
    res["max_abs_smd"] = float(max(np.abs(causal.smd(x[np.isin(arm, [0, a])], (arm[np.isin(arm, [0, a])] == a) * 1)).max() for a in (1, 2)))
    ate, p = {}, {}
    xl = np.delete(x, [fx.columns.get_loc("zip_code_Rural"), fx.columns.get_loc("channel_Phone")], axis=1)
    for a, nm in dados.ARM_NAMES.items():
        s = np.isin(arm, [0, a])
        for o in ("visit", "conversion", "spend"):
            y = df[o].to_numpy(float)[s]
            t = (arm[s] == a).astype(int)
            d, se, pv = causal.ate_diff(y, t)
            dl, sel, _ = causal.ate_lin(y, t, xl[s])
            k = f"{nm}|{o}"
            ate[k] = dict(base=y[t == 0].mean(), diff=d, se=se, lo=d - 1.96 * se, hi=d + 1.96 * se, lin=dl, lin_se=sel)
            p[k] = pv
    for k, v in causal.holm(p).items():
        ate[k].update(p=p[k], p_holm=v)
    res["ate"] = ate

    # out-of-fold scores: every lead is scored by models that never saw it
    names = list(uplift.LEARNERS)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, arm))
    tau = {(a, k): np.zeros(n) for a in (1, 2) for k in names}
    tau_spend, proxy = np.zeros((n, 2)), np.zeros((n, 2))
    prop = np.zeros(n)
    mu_v, mu_s = np.zeros((n, 3)), np.zeros((n, 3))
    for tr, te in folds:
        for a in (0, 1, 2):
            i = tr[arm[tr] == a]
            mu_v[te, a] = uplift.gbm().fit(x[i], visit[i]).predict(x[te])
            mu_s[te, a] = uplift.ridge().fit(x[i], spend[i]).predict(x[te])
        prop[te] = mu_v[te, 0]
        for a in (1, 2):
            i = tr[np.isin(arm[tr], [0, a])]
            t = (arm[i] == a).astype(int)
            for k in names:
                tau[a, k][te] = uplift.LEARNERS[k](x[i], t, visit[i], x[te])
            tau_spend[te, a - 1] = uplift.dr_learner(x[i], t, spend[i], x[te], base=uplift.ridge)
            worth = causal.ate_diff(spend[i], t)[0] / causal.ate_diff(visit[i], t)[0]
            proxy[te, a - 1] = tau[a, "DR-ridge"][te] * worth
    pa = np.bincount(arm) / n

    def psi(mu, y, a):
        return mu[:, a] - mu[:, 0] + (arm == a) * (y - mu[:, a]) / pa[a] - (arm == 0) * (y - mu[:, 0]) / pa[0]

    res["qini"] = {}
    for a, nm in dados.ARM_NAMES.items():
        scores = {"propensity": prop, "history (RFM-like)": df["history"].to_numpy(float),
                  **{k: tau[a, k] for k in names}}
        res["qini"][nm] = qini_table(scores, psi(mu_v, visit, a))
        dec = np.argsort(np.argsort(-tau[a, "DR-ridge"], kind="stable")) * 5 // n
        ps = psi(mu_v, visit, a)
        res.setdefault("quintiles", {})[nm] = [
            dict(pred=float(tau[a, "DR-ridge"][dec == q].mean()), obs=float(ps[dec == q].mean()),
                 se=float(ps[dec == q].std(ddof=1) / np.sqrt((dec == q).sum())), base=float(visit[(dec == q) & (arm == 0)].mean()))
            for q in range(5)]
    res["corr_prop_uplift_womens"] = float(np.corrcoef(prop, tau[2, "DR-ridge"])[0, 1])

    # policies, all under the same capacity
    ps = np.column_stack([psi(mu_s, spend, 1), psi(mu_s, spend, 2)])
    rng = np.random.default_rng(SEED)

    def top(score, acts):
        out = np.zeros(n, int)
        for _, te in folds:
            c = [int(CAP_ARM * len(te))] * 2
            left = int(CAP_TOTAL * len(te))
            for i in te[np.argsort(-score[te], kind="stable")]:
                if left == 0:
                    break
                for a in (acts[i], 3 - acts[i]):
                    if c[a - 1] > 0:
                        out[i] = a
                        c[a - 1] -= 1
                        left -= 1
                        break
        return out

    def solve(value):
        out = np.zeros(n, int)
        for _, te in folds:
            v = MARGIN * value[te] - COST
            out[te] = politica.allocate(v, COST, np.full(2, int(CAP_ARM * len(te))), COST[0] * int(CAP_TOTAL * len(te)))
        return out

    matched = np.where(df["womens"] > df["mens"], 2, 1)
    pol = {"Random leads": top(rng.uniform(size=n), matched),
           "Top propensity": top(prop, matched),
           "Top past spend (RFM-like)": top(df["history"].to_numpy(float), matched),
           "MILP on direct spend uplift": solve(tau_spend),
           "MILP on visit uplift x value per visit": solve(proxy)}
    res["policy"], val = {}, {}
    for k, a in pol.items():
        m, lo, hi, v = politica.policy_value(a, ps, MARGIN, COST)
        val[k] = v
        res["policy"][k] = dict(per_1000=m * 1000, lo=lo * 1000, hi=hi * 1000, mens=float((a == 1).mean()), womens=float((a == 2).mean()))
    for k in pol:
        d = val[k] - val["Random leads"]
        se = d.std(ddof=1) / np.sqrt(n)
        res["policy"][k].update(vs_random=d.mean() * 1000, vr_lo=(d.mean() - 1.96 * se) * 1000, vr_hi=(d.mean() + 1.96 * se) * 1000)
    for a, nm in dados.ARM_NAMES.items():
        m, lo, hi, _ = politica.policy_value(np.full(n, a), ps, MARGIN, COST)
        res["policy"][f"(no capacity limit) everyone gets {nm}"] = dict(per_1000=m * 1000, lo=lo * 1000, hi=hi * 1000)

    res["obs"] = observational_exercise(df, x, np.random.default_rng(SEED))
    best = res["policy"]["MILP on visit uplift x value per visit"]
    sd = np.std(spend, ddof=1) * MARGIN
    gain = best["vs_random"] / 1000
    res["next_test"] = dict(sd_margin=sd, gain_per_lead=gain,
                            n_per_arm_margin=int(np.ceil(2 * (1.96 + 0.8416) ** 2 * sd**2 / gain**2)),
                            n_per_arm_visit_1pp=causal.n_per_arm(visit[arm == 0].mean(), 0.01))
    out = dados.RAIZ / "resultados" / "metricas.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
