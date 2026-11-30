import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack


def allocate(value, cost, cap_arm, budget):
    """Pick at most one action per lead. value, cost: (n, k)/(k,). Returns 0 = no contact, 1..k."""
    n, k = value.shape
    idx = np.arange(n * k)
    one = csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), idx)), shape=(n, n * k))
    cap = csr_matrix((np.ones(n * k), (np.tile(np.arange(k), n), idx)), shape=(k, n * k))
    bud = csr_matrix(np.tile(cost, n)[None, :])
    res = milp(-value.ravel(), integrality=np.ones(n * k), bounds=Bounds(0, 1),
               constraints=LinearConstraint(vstack([one, cap, bud]), -np.inf,
                                            np.concatenate([np.ones(n), cap_arm, [budget]])),
               options={"mip_rel_gap": 1e-4, "time_limit": 120})
    if res.x is None:
        raise RuntimeError(res.message)
    x = res.x.reshape(n, k) > 0.5
    return np.where(x.any(1), x.argmax(1) + 1, 0)


def policy_value(action, psi_arm, margin, cost, n_boot=1000, seed=42):
    """Incremental net value per lead vs contacting nobody. psi_arm: (n, k) AIPW effect signals."""
    n = len(action)
    v = np.zeros(n)
    for a in range(1, psi_arm.shape[1] + 1):
        s = action == a
        v[s] = margin * psi_arm[s, a - 1] - cost[a - 1]
    se = v.std(ddof=1) / np.sqrt(n)
    return float(v.mean()), float(v.mean() - 1.96 * se), float(v.mean() + 1.96 * se), v
