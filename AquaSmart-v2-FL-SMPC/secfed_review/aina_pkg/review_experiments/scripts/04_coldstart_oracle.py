"""Cold-start check on the sample: EB-diag vs oracle-lambda proximal, alpha=0.1 and alpha=0.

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

# ---- cold start (recorded cell 6) ----
import numpy as np, pandas as pd, pickle
from scipy.stats import binomtest
goodc, datac = pickle.load(open(CACHE,'rb'))
Dc = 7; NL = [5,10,20,50,100]; SEEDSC = range(5); PER_D = 250; LAMG = [0.01,0.1,1,10,100]
def Zfc(a,mu,sd): return np.column_stack(((a[:,:Dc]-mu)/sd, np.ones(len(a))))
Rr = np.eye(Dc+1); Rr[-1,-1] = 0
rows = []
for alpha in [0.1, 0.0]:
    for tgt in goodc:
        donors = [s for s in goodc if s != tgt]
        for seed in SEEDSC:
            rg = np.random.default_rng(seed*7 + goodc.index(tgt))
            def samp(s, ms, n):
                a = np.vstack([datac[(s,m)] for m in ms]); return a[rg.choice(len(a), min(n,len(a)), replace=False)]
            dd = {s: samp(s, range(12), PER_D*12) for s in donors}
            allx = np.vstack([v[:,:Dc] for v in dd.values()]); mu, sd = allx.mean(0), allx.std(0)
            Zs = {s: Zfc(v,mu,sd) for s,v in dd.items()}; ys = {s: v[:,Dc] for s,v in dd.items()}
            A = {s: Zs[s].T@Zs[s] for s in donors}; b = {s: Zs[s].T@ys[s] for s in donors}; n = {s: len(ys[s]) for s in donors}
            N = sum(n.values()); thT = np.linalg.solve(sum(A.values())/N + alpha*Rr + 1e-8*np.eye(Dc+1), sum(b.values())/N)
            Ari = {s: np.linalg.inv(A[s] + n[s]*alpha*Rr + 1e-8*np.eye(Dc+1)) for s in donors}; ths = {s: Ari[s]@b[s] for s in donors}
            th0 = sum(n[s]*ths[s] for s in donors)/N
            s2 = {s: float(np.sum((ys[s]-Zs[s]@ths[s])**2)/(n[s]-Dc-1)) for s in donors}; s2bar = np.mean(list(s2.values()))
            Mm = sum(np.outer(ths[s]-th0, ths[s]-th0) - s2[s]*(Ari[s]@A[s]@Ari[s]) for s in donors)/len(donors)
            Sdiag = np.diag(np.maximum(np.diag(Mm), 1e-8)); Pd = np.linalg.inv(Sdiag)
            tt = np.vstack([datac[(tgt,m)] for m in range(12,24)]); Zt = Zfc(tt,mu,sd); yt = tt[:,Dc]
            lab = samp(tgt, range(12), max(NL))
            for nl in NL:
                Zl = Zfc(lab[:nl],mu,sd); yl = lab[:nl,Dc]; out = {'regional': thT}
                out['eb_diag'] = np.linalg.solve(Zl.T@Zl/s2bar + Pd, Zl.T@yl/s2bar + Pd@thT)
                for lam in LAMG:
                    out['prox lam=%g' % lam] = np.linalg.solve(Zl.T@Zl/nl + alpha*Rr + lam*np.eye(Dc+1), Zl.T@yl/nl + lam*thT)
                for k, w in out.items():
                    rows.append(dict(alpha=alpha, target=tgt, seed=seed, n=nl, method=k, rmse=float(np.sqrt(np.mean((Zt@w-yt)**2)))))
cdf = pd.DataFrame(rows)
mean = cdf.groupby(['alpha','n','method']).rmse.mean().unstack('method')
res = []
for (al, nl), r in mean.iterrows():
    pc = [c for c in r.index if c.startswith('prox')]; best = r[pc].idxmin()
    s = cdf[(cdf.alpha==al)&(cdf.n==nl)].groupby(['target','method']).rmse.mean().unstack()
    w = int(((s[best] - s['eb_diag']) > 0).sum()); wr = int(((s['regional'] - s['eb_diag']) > 0).sum())
    res.append(dict(alpha=al, labels=nl, rmse_eb_diag=round(r['eb_diag'],4), oracle_prox=best, rmse_oracle_prox=round(r[best],4),
                    gain_vs_oracle_pct=round(100*(r[best]-r['eb_diag'])/r[best],2), eb_wins_vs_oracle=w, p_sign=binomtest(w,15,0.5).pvalue,
                    rmse_regional=round(r['regional'],4), eb_wins_vs_regional=wr))
C = pd.DataFrame(res)
p = C.p_sign.values; o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
for i, j in enumerate(o): run = max(run, (m-i)*p[j]); adj[j] = min(1, run)
C['p_sign_holm'] = adj
C.to_csv('baselines/coldstart_oracle_sampled.csv', index=False)
print(C.drop(columns=['p_sign']).round(4).to_string(index=False))