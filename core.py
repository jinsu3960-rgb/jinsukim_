"""
Numeric core for the Quantum ELS Pricer (Streamlit port).

Pricing engine: classical multi-asset Monte Carlo (risk-neutral GBM).
ELS structure : worst-of step-down autocallable with knock-in.

This is a faithful port of the JavaScript core that was validated in Node.
The PRNG differs (NumPy Generator vs mulberry32), so individual draws are not
bit-identical, but the model, estimators and Greeks definitions are the same.
Common-random-number Greeks work because every simulate_els() call re-seeds with
the same seed, so bumped revaluations share the same random sequence.
"""

import math
import numpy as np


# ----------------------------------------------------------------------
# Linear algebra
# ----------------------------------------------------------------------
def cholesky(A):
    """Lower-triangular Cholesky with clamping (mirrors the JS implementation,
    robust to a user-edited correlation matrix that is not quite PD)."""
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1):
            s = A[i, j] - float(np.dot(L[i, :j], L[j, :j]))
            if i == j:
                L[i, j] = math.sqrt(max(s, 1e-12))
            else:
                denom = L[j, j] if L[j, j] != 0 else 1e-12
                L[i, j] = s / denom
    return L


# ----------------------------------------------------------------------
# Core simulation
# ----------------------------------------------------------------------
def simulate_els(cfg, ov=None):
    """Price a worst-of step-down autocallable ELS by Monte Carlo.

    cfg keys:
      assets       : list of dicts {name, S0, K, vol, q}
      corr         : n x n correlation matrix (list/array)
      r            : risk-free rate (decimal)
      T            : maturity in years
      obsTimes     : list of observation times (years), last == T
      obsBarriers  : list of autocall/redemption barriers (decimal), len == obsTimes
      kiBarrier    : knock-in barrier (decimal)
      notional     : face value
      couponRate   : coupon p.a. (decimal)
      stepsPerYear : monitoring grid resolution
      nPaths       : number of paths
      seed         : PRNG seed (int)
    ov (optional overrides for Greeks): assets / r / T / obsTimes
    """
    ov = ov or {}
    assets = ov.get("assets", cfg["assets"])
    r = ov.get("r", cfg["r"])
    T = ov.get("T", cfg["T"])
    obs_times = ov.get("obsTimes", cfg["obsTimes"])

    n = len(assets)
    L = cholesky(cfg["corr"])
    spy = cfg["stepsPerYear"]
    dt = 1.0 / spy
    sqrtdt = math.sqrt(dt)
    nSteps = max(1, round(T * spy))
    obs_steps = [min(nSteps, max(1, round(t * spy))) for t in obs_times]
    obs_steps[-1] = nSteps
    m = len(obs_times)
    barriers = cfg["obsBarriers"]
    ki = cfg["kiBarrier"]
    N = cfg["notional"]
    c0 = cfg["couponRate"]

    S0 = np.array([a["S0"] for a in assets], dtype=float)
    K = np.array([a["K"] for a in assets], dtype=float)
    vol = np.array([a["vol"] for a in assets], dtype=float)
    q = np.array([a["q"] for a in assets], dtype=float)

    drift = (r - q - 0.5 * vol * vol) * dt          # (n,)
    volS = vol * sqrtdt                              # (n,)

    rng = np.random.default_rng(int(cfg["seed"]) & 0xFFFFFFFF)
    P = int(cfg["nPaths"])

    logS = np.tile(np.log(S0), (P, 1))               # (P, n)

    worst0 = float((S0 / K).min())
    ki_hit = np.full(P, worst0 <= ki + 1e-12)
    active = np.ones(P, dtype=bool)
    payoff = np.zeros(P)
    pay_time = np.zeros(P)
    out_idx = np.full(P, -1, dtype=int)
    worst_final = np.ones(P)

    obs_at = {}
    for idx, s in enumerate(obs_steps):
        obs_at[s] = idx  # distinct obs times -> distinct steps in practice

    Lt = L.T
    for s in range(1, nSteps + 1):
        Z = rng.standard_normal((P, n))
        E = Z @ Lt                                   # correlated normals (P, n)
        logS += drift + volS * E
        pf = np.exp(logS) / K                        # (P, n)
        worst = pf.min(axis=1)                       # (P,)
        ki_hit |= worst <= ki + 1e-12

        if s in obs_at:
            k = obs_at[s]
            t = obs_times[k]
            if k < m - 1:
                trig = active & (worst >= barriers[k] - 1e-12)
                payoff[trig] = N * (1 + c0 * t)
                pay_time[trig] = t
                out_idx[trig] = k
                active[trig] = False
            else:
                idxA = active.copy()
                worst_final[idxA] = worst[idxA]
                redeem = idxA & ((worst >= barriers[m - 1] - 1e-12) | (~ki_hit))
                loss = idxA & ~((worst >= barriers[m - 1] - 1e-12) | (~ki_hit))
                payoff[redeem] = N * (1 + c0 * T)
                pay_time[redeem] = T
                out_idx[redeem] = m - 1
                payoff[loss] = N * worst[loss]
                pay_time[loss] = T
                out_idx[loss] = m
                active[:] = False

    disc = np.exp(-r * pay_time)
    non_loss = out_idx < m
    base_zero = np.where(non_loss, N, N * worst_final)
    A = float(np.mean(disc * base_zero))
    B = float(np.mean(np.where(non_loss, disc * N * pay_time, 0.0)))
    pv0 = A + c0 * B
    fair = (N - A) / B if B > 1e-9 else float("nan")

    pv = disc * payoff
    sdPV = float(pv.std())
    ret = payoff / N - 1.0

    with np.errstate(divide="ignore", invalid="ignore"):
        ann = np.log(payoff / N) / pay_time
    eAnn = float(np.mean(ann))
    eRet = float(np.mean(ret))
    eHold = float(np.mean(pay_time))
    loss_mask = payoff < N
    pLoss = float(np.mean(loss_mask))
    eLoss = float(np.mean(np.where(loss_mask, (N - payoff) / N, 0.0)))

    oc = np.array([float(np.mean(out_idx == k)) for k in range(m)] +
                  [float(np.mean(out_idx == m))])

    sdPctOfN = sdPV / N * 100.0
    se = sdPctOfN / math.sqrt(P)

    return {
        "pv0": pv0, "fair": fair,
        "pvPct": pv0 / N * 100.0, "fairPct": fair * 100.0,
        "pLoss": pLoss, "eLoss": eLoss, "eRet": eRet, "eAnn": eAnn, "eHold": eHold,
        "sdPctOfN": sdPctOfN, "se": se,
        "outcomes": oc, "rets": ret,
    }


def pv_at(cfg, ov=None):
    return simulate_els(cfg, ov)["pv0"]


def compute_greeks(cfg, pv0):
    """Bump-and-revalue Greeks with common random numbers.
    Definitions match the original: values are in % of notional (par).
      delta : (+1% spot), gamma : (per 1%^2), vega : (+1 vol point), rho : (+10bp)
    """
    N = cfg["notional"]
    n = len(cfg["assets"])
    h, dv, dr = 0.01, 0.01, 0.0010
    delta, gamma, vega = [], [], []

    for i in range(n):
        up = [dict(x, S0=x["S0"] * (1 + h)) if j == i else dict(x)
              for j, x in enumerate(cfg["assets"])]
        dn = [dict(x, S0=x["S0"] * (1 - h)) if j == i else dict(x)
              for j, x in enumerate(cfg["assets"])]
        pu = pv_at(cfg, {"assets": up})
        pd = pv_at(cfg, {"assets": dn})
        delta.append((pu - pd) / 2 / N * 100)
        gamma.append((pu - 2 * pv0 + pd) / N * 100)

    for i in range(n):
        up = [dict(x, vol=x["vol"] + dv) if j == i else dict(x)
              for j, x in enumerate(cfg["assets"])]
        dn = [dict(x, vol=max(1e-4, x["vol"] - dv)) if j == i else dict(x)
              for j, x in enumerate(cfg["assets"])]
        vega.append((pv_at(cfg, {"assets": up}) - pv_at(cfg, {"assets": dn})) / 2 / N * 100)

    ru = pv_at(cfg, {"r": cfg["r"] + dr})
    rd = pv_at(cfg, {"r": cfg["r"] - dr})
    rho = (ru - rd) / 2 / N * 100
    return {"delta": delta, "gamma": gamma, "vega": vega, "rho": rho}


# ----------------------------------------------------------------------
# Sample worst-of trajectories (for the "scope" chart)
# ----------------------------------------------------------------------
def sample_paths(cfg, count):
    a = cfg["assets"]
    n = len(a)
    L = cholesky(cfg["corr"])
    spy = 26
    dt = 1.0 / spy
    sqrtdt = math.sqrt(dt)
    nSteps = round(cfg["T"] * spy)
    obs_steps = [round(t * spy) for t in cfg["obsTimes"]]
    obs_steps[-1] = nSteps
    m = len(cfg["obsTimes"])
    S0 = np.array([x["S0"] for x in a], float)
    K = np.array([x["K"] for x in a], float)
    vol = np.array([x["vol"] for x in a], float)
    qd = np.array([x["q"] for x in a], float)
    drift = (cfg["r"] - qd - 0.5 * vol * vol) * dt
    volS = vol * sqrtdt
    rng = np.random.default_rng(999)
    Lt = L.T

    times = [round(s * dt, 3) for s in range(nSteps + 1)]
    barrier_series = []
    for s in range(nSteps + 1):
        bIdx = m - 1
        for k in range(m):
            if s <= obs_steps[k]:
                bIdx = k
                break
        barrier_series.append(cfg["obsBarriers"][bIdx] * 100)
    ki_series = [cfg["kiBarrier"] * 100] * (nSteps + 1)

    paths = []
    meta = []
    for p in range(count):
        logS = np.log(S0).copy()
        series = [float(min(S0 / K) * 100)]
        ki_hit = False
        out_idx = m - 1
        stop = nSteps
        obs_ptr = 0
        for s in range(1, nSteps + 1):
            Z = rng.standard_normal(n)
            E = Z @ Lt
            logS += drift + volS * E
            worst = float((np.exp(logS) / K).min())
            if worst <= cfg["kiBarrier"]:
                ki_hit = True
            series.append(worst * 100)
            if obs_ptr < m and s == obs_steps[obs_ptr]:
                if obs_ptr < m - 1:
                    if worst >= cfg["obsBarriers"][obs_ptr]:
                        out_idx = obs_ptr
                        stop = s
                        break
                else:
                    if worst >= cfg["obsBarriers"][m - 1] or not ki_hit:
                        out_idx = m - 1
                    else:
                        out_idx = m
                    stop = s
                    break
                obs_ptr += 1
        # pad with NaN after redemption so the line ends cleanly
        while len(series) <= nSteps:
            series.append(float("nan"))
        for s in range(stop + 1, nSteps + 1):
            series[s] = float("nan")
        paths.append(series)
        meta.append({"outIdx": out_idx, "loss": out_idx == m})

    return {"times": times, "barrier": barrier_series, "ki": ki_series,
            "paths": paths, "meta": meta}


# ----------------------------------------------------------------------
# CSV / sample data -> annualized vol + correlation
# ----------------------------------------------------------------------
def stats_from_columns(cols):
    """cols: list of {name, prices(list)}.  Returns vols (annualized, 252d),
    correlation matrix, and number of usable observations."""
    rets = []
    for c in cols:
        p = np.asarray(c["prices"], float)
        p = p[np.isfinite(p) & (p > 0)]
        lr = np.diff(np.log(p)) if p.size > 1 else np.array([])
        rets.append(lr)
    min_len = min((r.size for r in rets), default=0)
    if min_len < 2:
        n = len(cols)
        return {"vols": [0.2] * n,
                "corr": [[1.0 if i == j else 0.5 for j in range(n)] for i in range(n)],
                "obs": min_len + 1}
    al = [r[r.size - min_len:] for r in rets]
    means = [float(np.mean(r)) for r in al]
    vols = [float(math.sqrt(np.var(r, ddof=1) * 252)) for r in al]
    n = len(cols)
    corr = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            cov = float(np.sum((al[i] - means[i]) * (al[j] - means[j])) / max(1, min_len - 1))
            si = vols[i] / math.sqrt(252)
            sj = vols[j] / math.sqrt(252)
            corr[i][j] = 1.0 if i == j else max(-0.999, min(0.999, cov / (si * sj if si * sj != 0 else 1e-9)))
    return {"vols": vols, "corr": corr, "obs": min_len + 1}


def make_sample_columns():
    names = ["Index A (synthetic)", "Index B (synthetic)", "Index C (synthetic)"]
    vols = [0.18, 0.22, 0.25]
    corr = [[1, 0.55, 0.45], [0.55, 1, 0.6], [0.45, 0.6, 1]]
    L = cholesky(corr)
    rng = np.random.default_rng(7)
    days = 504
    dt = 1.0 / 252
    px = [[100.0] for _ in names]
    Lt = L.T
    for s in range(1, days + 1):
        Z = rng.standard_normal(3)
        E = Z @ Lt
        for i in range(3):
            mu = 0.04
            px[i].append(px[i][s - 1] * math.exp((mu - 0.5 * vols[i] ** 2) * dt
                                                  + vols[i] * math.sqrt(dt) * E[i]))
    return [{"name": names[i], "prices": px[i]} for i in range(3)]


# ----------------------------------------------------------------------
# Quantum sample-efficiency illustration (theoretical scaling)
# ----------------------------------------------------------------------
def quantum_panel(N0, se0):
    """se0 : empirical MC standard error (% of par) at N0 samples.
    Returns the convergence line data and the target-error table,
    using classical 1/sqrt(N) vs quantum amplitude-estimation 1/N scaling."""
    qline = []
    for ee in range(48):
        N = N0 / 16 * (1.30 ** ee)
        qline.append({"N": N, "cl": se0 * math.sqrt(N0 / N), "q": se0 * (N0 / N)})
    targets = []
    for bp in (10, 5, 2, 1):
        eps = bp / 100.0
        targets.append({"bp": bp,
                        "cl": N0 * (se0 / eps) ** 2,
                        "q": N0 * (se0 / eps)})
    return {"qline": qline, "targets": targets}
