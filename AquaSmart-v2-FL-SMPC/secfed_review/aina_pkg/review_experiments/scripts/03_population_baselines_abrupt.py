"""Sampled benchmark (offsets 0/0.3/1, 20/100 labels): DLMM-style REML prior, target-only adaptive-Q KF and oracle-lambda proximal vs KF-site; site sign tests (Table 2 of mainRihab).

Inputs (environment variables):
  SECFED_CACHE  sampled BDG2 cache (bdg2_cache.pkl), built by
                AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg/correction_v15a/original/bdg2_load.py
  SECFED_PKG    path to AquaSmart-v2-FL-SMPC/secfed_review/aina_pkg (default: two folders above this script)
  SECFED_OUT    output folder (default: ./results)
"""
import os, sys
CACHE = os.path.abspath(os.environ.get('SECFED_CACHE', 'bdg2_cache.pkl'))
PKG = os.path.abspath(os.environ.get('SECFED_PKG', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
OUT = os.path.abspath(os.environ.get('SECFED_OUT', 'results'))
os.makedirs(OUT, exist_ok=True); os.chdir(OUT)
SCRATCH = os.path.join(OUT, 'scratch'); os.makedirs(SCRATCH, exist_ok=True)
for _d in ('recovery', 'tests', 'baselines', 'dt_check', 'leakage'): os.makedirs(_d, exist_ok=True)

# ---- recorded cell 4 ----
import numpy as np, pandas as pd, math, pickle
from scipy.optimize import minimize
src = open(os.path.join(PKG, 'correction_v15a', 'original', 'ss_twin_v2.py')).read().split("if __name__ == '__main__':")[0]
src = src.replace("open('bdg2_cache.pkl', 'rb')", "open(%r, 'rb')" % CACHE)
ns = {}; exec(src, ns)
good, data, Zf, release, local_stats, ridge = ns['good'], ns['data'], ns['Zf'], ns['release'], ns['local_stats'], ns['ridge']
D, P, ALPHA, R = ns['D'], ns['P'], ns['ALPHA'], ns['R']
SEEDS, NLAB, SHIFTS, SHIFT_M = ns['SEEDS'], ns['NLAB'], ns['SHIFTS'], ns['SHIFT_M']

def reml_prior(stats):
    """DLMM-style random-intercept-and-slope model from per-site sums (A=Z'Z, b=Z'y, yy=y'y, n):
    y_k ~ N(Z_k beta, s2 I + Z_k T Z_k'), T diagonal; REML via Woodbury on the sums only."""
    def nll(par, ret=False):
        s2 = math.exp(par[0]); T = np.exp(par[1:])
        XtVX = np.zeros((P, P)); XtVy = np.zeros(P); parts = []
        for (A, b, yy, n) in stats:
            C = np.linalg.inv(np.diag(s2 / T) + A)
            XtVX += (A - A @ C @ A) / s2; XtVy += (b - A @ C @ b) / s2
            parts.append((A, b, yy, n, C))
        beta = np.linalg.solve(XtVX, XtVy); ll = 0.0
        for (A, b, yy, n, C) in parts:
            rr = yy - 2 * beta @ b + beta @ A @ beta; Zr = b - A @ beta
            q = (rr - Zr @ C @ Zr) / s2
            ld = n * math.log(s2) + np.linalg.slogdet(np.eye(P) + (T[:, None] * A) / s2)[1]
            ll += -0.5 * (ld + q)
        ll += -0.5 * np.linalg.slogdet(XtVX)[1]
        return (beta, s2, T) if ret else -ll
    x0 = np.r_[math.log(0.3), np.full(P, math.log(0.05))]
    opt = minimize(nll, x0, method='L-BFGS-B', bounds=[(-8, 3)] * (P + 1))
    return nll(opt.x, True)

REML_CACHE = {}
def reml_for(donors):
    key = tuple(donors)
    if key not in REML_CACHE:
        mu, sd, st = local_stats(donors)
        stats = []
        for s in donors:
            a = np.vstack([data[(s, m)] for m in range(12)]); Z = Zf(a, mu, sd); y = a[:, D]
            stats.append((Z.T @ Z, Z.T @ y, float(y @ y), len(y)))
        REML_CACHE[key] = reml_prior(stats)
    return REML_CACHE[key]

LAMS = [0.01, 0.1, 1, 10, 100]
def run_new():
    rows = []
    for ti, tgt in enumerate(good):
        donors = [s for s in good if s != tgt]
        beta, s2r, Tr = reml_for(donors)
        for seed in SEEDS:
            hp = release(donors)
            mu, sd, thT, s2, nu0, Sig, Q = hp['mu'], hp['sd'], hp['thT'], hp['s2'], hp['nu0'], hp['Sig'], hp['Q']
            for nl in NLAB:
                rg = np.random.default_rng(1000 * seed + 10 * ti + nl)   # identical label draws to the paper benchmark
                months = list(range(12, 24)); Zm = {m: Zf(data[(tgt, m)], mu, sd) for m in months}
                labidx = {m: rg.choice(len(data[(tgt, m)]), nl, replace=False) for m in months}
                for delta in SHIFTS:
                    ym = {m: data[(tgt, m)][:, D] + (delta if m >= SHIFT_M else 0.0) for m in months}
                    # variants: (init mean, init cov, Q mode, noise prior mean)
                    V = {'KF-site (SecFed)': (thT, Sig, 'pop', s2),
                         'REML prior, Q=0': (beta, np.diag(Tr), 'zero', s2r),
                         'REML prior + SecFed Q': (beta, np.diag(Tr), 'pop', s2r),
                         'Adaptive-Q KF (target only)': (thT, Sig, 'adapt', s2)}
                    state = {k: [v[0].copy(), v[1].copy(), nu0 * v[3], 0, np.zeros(P), 0] for k, v in V.items()}
                    hZ, hy = [], []
                    for t in months:
                        Zt, yt = Zm[t], ym[t]; Zl, yl = Zt[labidx[t]], yt[labidx[t]]
                        preds = {}
                        for W in [3, 99]:
                            for lam in LAMS:
                                preds['Prox W%d lam=%g' % (W, lam)] = ridge(np.vstack(hZ[-W:]), np.concatenate(hy[-W:]), lam, thT) if hZ else thT
                                preds['Prox a0 W%d lam=%g' % (W, lam)] = (np.linalg.solve(np.vstack(hZ[-W:]).T @ np.vstack(hZ[-W:]) / len(np.concatenate(hy[-W:])) + lam * np.eye(P),
                                    np.vstack(hZ[-W:]).T @ np.concatenate(hy[-W:]) / len(np.concatenate(hy[-W:])) + lam * thT) if hZ else thT)
                        for k, (m0, P0, qm, s2p) in V.items():
                            th, Pm, S, nsn, Qacc, nq = state[k]
                            sk = max(S / (nu0 + nsn), 0.1 * s2p)
                            preds[k] = th
                            e = yl - Zl @ th; hq = np.einsum('ij,jk,ik->i', Zl, Pm, Zl)
                            Pi = np.linalg.inv(Pm); Pn = np.linalg.inv(Pi + Zl.T @ Zl / sk); thn = Pn @ (Pi @ th + Zl.T @ yl / sk)
                            if qm == 'pop': Qn = Q
                            elif qm == 'zero': Qn = np.zeros((P, P))
                            else:   # covariance matching on the target's own state corrections (Mohamed-Schwarz style), diagonal
                                Qacc = Qacc + (thn - th) ** 2; nq += 1; Qn = np.diag(np.maximum(Qacc / nq - np.diag(Pn) * 0, 1e-8))
                            state[k] = [thn, Pn + Qn, S + float(np.sum(e ** 2 - hq)), nsn + nl, Qacc, nq]
                        for k, w in preds.items():
                            rows.append(dict(target=tgt, seed=seed, nlab=nl, delta=delta, month=t + 1, method=k,
                                             rmse=float(np.sqrt(np.mean((Zt @ w - yt) ** 2)))))
                        hZ.append(Zl); hy.append(yl)
    return pd.DataFrame(rows)
newdf = run_new()
import os; os.makedirs('baselines', exist_ok=True)
newdf.to_csv(os.path.join(SCRATCH, 'dyn_new_rows.csv'), index=False)
t = newdf.groupby(['delta', 'nlab', 'method']).rmse.mean().unstack(['delta', 'nlab'])
print(t.loc[[m for m in t.index if not m.startswith('Prox')]].round(4).to_string())
prox = t.loc[[m for m in t.index if m.startswith('Prox W')]]; prox0 = t.loc[[m for m in t.index if m.startswith('Prox a0')]]
print('oracle prox (alpha=0.1):', prox.min().round(4).to_dict()); print('argmin:', prox.idxmin().to_dict())
print('oracle prox (alpha=0):', prox0.min().round(4).to_dict())
# ---- site-level paired comparisons (recorded cell 5) ----
import numpy as np, pandas as pd, os
from scipy.stats import binomtest
os.makedirs('baselines', exist_ok=True)
# ---- dynamic: per-site mean RMSE (over seeds, months), paired against KF-site
t = newdf.groupby(['delta','nlab','method']).rmse.mean().unstack(['delta','nlab'])
prox_or = t.loc[[m for m in t.index if m.startswith('Prox W')]].idxmin()
prox0_or = t.loc[[m for m in t.index if m.startswith('Prox a0')]].idxmin()
site = newdf.groupby(['delta','nlab','target','method']).rmse.mean()
rows = []
for (dl, nl) in t.columns:
    s = site.loc[(dl, nl)].unstack('method')
    comps = {'REML prior, Q=0': 'REML prior, Q=0', 'REML prior + SecFed Q': 'REML prior + SecFed Q',
             'Adaptive-Q KF (target only)': 'Adaptive-Q KF (target only)',
             'Oracle-lambda proximal (alpha=0.1)': prox_or[(dl, nl)], 'Oracle-lambda proximal (alpha=0)': prox0_or[(dl, nl)]}
    for name, col in comps.items():
        d = s[col] - s['KF-site (SecFed)']           # >0 means KF-site better
        w = int((d > 0).sum())
        rows.append(dict(shift=dl, labels=nl, comparator=name, comparator_setting=col,
                         rmse_kf_site=round(float(t.loc['KF-site (SecFed)', (dl, nl)]), 4), rmse_comparator=round(float(t.loc[col, (dl, nl)]), 4),
                         gain_pct=round(100 * float((t.loc[col, (dl, nl)] - t.loc['KF-site (SecFed)', (dl, nl)]) / t.loc[col, (dl, nl)]), 2),
                         kf_site_wins=w, p_sign=binomtest(w, 15, 0.5).pvalue))
B = pd.DataFrame(rows)
p = B.p_sign.values; o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
B['p_sign_holm'] = adj
B.to_csv('baselines/baselines_sampled.csv', index=False)
print(B.drop(columns=['comparator_setting','p_sign']).round(4).to_string(index=False))