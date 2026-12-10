"""Synthetic recovery study of the SecFed moment estimators (Sigma_theta, Q, noise moments), plus the alpha=0 attribution check.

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

# ---- recovery study (recorded cell 2) ----
import numpy as np, pandas as pd
# Random-walk population model with known parameters; estimators copied from release() in ss_twin_v2.py (unclipped regional solve)
K, M, D = 15, 12, 7; P = D + 1; ALPHA = 0.1
R = np.eye(P); R[-1, -1] = 0
V0 = np.r_[np.full(D, 0.04), 0.20]          # initial between-site dispersion (my pick)
QT = np.r_[np.full(D, 0.004), 0.02]         # true process (drift) variance per month (my pick)
TH0 = np.r_[np.linspace(-0.3, 0.3, D), 5.0] # population mean
NU, S2 = 10.0, 0.24                         # site noise ~ scaled-inv-chi2(NU, S2): mean NU*S2/(NU-2)=0.30
def one(n, rng, qscale=1.0):
    Q = QT * qscale
    st = {}
    for k in range(K):
        sk = NU * S2 / rng.chisquare(NU)
        th = TH0 + rng.normal(0, np.sqrt(V0))
        for m in range(M):
            if m > 0: th = th + rng.normal(0, np.sqrt(Q))
            Z = np.column_stack((rng.normal(size=(n, D)), np.ones(n)))
            y = Z @ th + rng.normal(0, np.sqrt(sk), n)
            A = Z.T @ Z; Ari = np.linalg.inv(A + n * ALPHA * R); est = Ari @ (Z.T @ y)
            st[(k, m)] = dict(A=A, b=Z.T @ y, n=n, th=est, S=Ari @ A @ Ari,
                              rss=float(np.sum((y - Z @ est) ** 2)), dof=n - P)
    N = K * M * n
    A = sum(v['A'] for v in st.values()); b = sum(v['b'] for v in st.values())
    thT = np.linalg.solve(A / N + ALPHA * R, b / N)
    s2k = np.array([sum(st[(k, m)]['rss'] for m in range(M)) / sum(st[(k, m)]['dof'] for m in range(M)) for k in range(K)])
    s2 = s2k.mean(); var2 = (s2k ** 2).mean() - s2 ** 2
    Md = sum(np.diag(np.outer(st[(k, m)]['th'] - thT, st[(k, m)]['th'] - thT) - s2 * st[(k, m)]['S']) for k in range(K) for m in range(M)) / (M * K)
    Dd = sum(np.diag(np.outer(st[(k, m)]['th'] - st[(k, m - 1)]['th'], st[(k, m)]['th'] - st[(k, m - 1)]['th'])
                     - s2 * (st[(k, m)]['S'] + st[(k, m - 1)]['S'])) for k in range(K) for m in range(1, M)) / ((M - 1) * K)
    Sig = np.maximum(Md, 1e-8); Qh = np.maximum(Dd, 1e-8)
    nu0 = max(4 + 2 * s2 ** 2 / max(var2, 1e-12), 5.0)
    return Sig, Qh, s2, nu0, Q
rows = []
for qscale in [1.0, 0.25]:
    for n in [100, 500, 1500]:
        rng = np.random.default_rng(20261208 + n + int(qscale * 100))
        for r in range(200):
            Sig, Qh, s2, nu0, Q = one(n, rng, qscale)
            SigT = V0 + Q * (M - 1) / 2          # estimand: mean site-period dispersion around the population mean
            rows.append(dict(qscale=qscale, n=n, rep=r,
                 sig_slope_rel=np.mean(Sig[:D] / SigT[:D]) - 1, sig_icpt_rel=Sig[D] / SigT[D] - 1,
                 q_slope_rel=np.mean(Qh[:D] / Q[:D]) - 1, q_icpt_rel=Qh[D] / Q[D] - 1,
                 s2_rel=s2 / (NU * S2 / (NU - 2)) - 1, nu0=nu0))
res = pd.DataFrame(rows)
import os; os.makedirs('recovery', exist_ok=True)
res.to_csv('recovery/recovery_replicates.csv', index=False)
summ = res.groupby(['qscale', 'n']).agg(
    sig_slope_bias=('sig_slope_rel', 'mean'), sig_slope_rmse=('sig_slope_rel', lambda x: np.sqrt(np.mean(x**2))),
    sig_icpt_bias=('sig_icpt_rel', 'mean'), q_slope_bias=('q_slope_rel', 'mean'),
    q_slope_rmse=('q_slope_rel', lambda x: np.sqrt(np.mean(x**2))), q_icpt_bias=('q_icpt_rel', 'mean'),
    q_icpt_rmse=('q_icpt_rel', lambda x: np.sqrt(np.mean(x**2))), s2_bias=('s2_rel', 'mean'),
    nu0_median=('nu0', 'median'), nu0_q25=('nu0', lambda x: x.quantile(.25)), nu0_q75=('nu0', lambda x: x.quantile(.75)))
summ.to_csv('recovery/recovery_summary.csv')
print(summ.round(3).to_string())
# ---- alpha=0 check, part (a) (recorded cell 3) ----
import numpy as np, pandas as pd
from scipy.stats import binomtest
# (a) attribution check: rerun the recovery model with alpha=0 (n=500, qscale=1, 100 replicates)
ALPHA_SAVED = ALPHA
ALPHA = 0.0
rng = np.random.default_rng(99)
rows = []
for r in range(100):
    Sig, Qh, s2, nu0, Q = one(500, rng, 1.0)
    SigT = V0 + Q * (M - 1) / 2
    rows.append(dict(sig_slope_rel=np.mean(Sig[:D] / SigT[:D]) - 1, sig_icpt_rel=Sig[D] / SigT[D] - 1,
                     q_slope_rel=np.mean(Qh[:D] / Q[:D]) - 1, q_icpt_rel=Qh[D] / Q[D] - 1, nu0=nu0))
ALPHA = ALPHA_SAVED
a0 = pd.DataFrame(rows); a0.to_csv('recovery/recovery_alpha0_n500.csv', index=False)
print('alpha=0, n=500: mean relative bias'); print(a0.mean().round(3).to_string())
print('ridge shrinkage factor (1+alpha)^-2 - 1 for alpha=0.1:', round(1 / 1.1 ** 2 - 1, 3))

