"""All six scenarios x budgets 5/10/20/100: KF-site vs Q=0, DLMM prior (Q=0 and SecFed Q) and target-only adaptive-Q KF; early-month analysis and sign tests (mainRihabV2 Sect. 4.4).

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

# ---- per-month records (recorded cell 9) ----
import sys, pickle, math, os, numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import binomtest
REPO = os.path.join(PKG, 'correction_v15c')
sys.path.insert(0, REPO)
import ss_math
from ss_math import design as Zf
D, P = ss_math.D, ss_math.P
good, data = pickle.load(open(CACHE, 'rb'))
def rows_of(site, months): return np.vstack([np.c_[data[(site, m)], np.full(len(data[(site, m)]), m)] for m in months])

def reml_prior(stats):
    def nll(par, ret=False):
        s2 = math.exp(par[0]); T = np.exp(par[1:]); XtVX = np.zeros((P, P)); XtVy = np.zeros(P); parts = []
        for (A, b, yy, n) in stats:
            C = np.linalg.inv(np.diag(s2 / T) + A); XtVX += (A - A @ C @ A) / s2; XtVy += (b - A @ C @ b) / s2; parts.append((A, b, yy, n, C))
        beta = np.linalg.solve(XtVX, XtVy); ll = 0.0
        for (A, b, yy, n, C) in parts:
            rr = yy - 2 * beta @ b + beta @ A @ beta; Zr = b - A @ beta
            ll += -0.5 * (n * math.log(s2) + np.linalg.slogdet(np.eye(P) + (T[:, None] * A) / s2)[1] + (rr - Zr @ C @ Zr) / s2)
        ll += -0.5 * np.linalg.slogdet(XtVX)[1]
        return (beta, s2, T) if ret else -ll
    opt = minimize(nll, np.r_[math.log(0.3), np.full(P, math.log(0.05))], method='L-BFGS-B', bounds=[(-8, 3)] * (P + 1))
    return nll(opt.x, True)

SCEN = ['none', 'abrupt_0.3', 'abrupt_1', 'ramp_1', 'recurrent_1', 'variance_1.5']   # same generator as full-row model.py
def shift(s, j, th):
    off = np.zeros(P); f = 1.
    if j >= 5:
        if s.startswith('abrupt'): off[-1] = float(s.split('_')[1])
        elif s == 'ramp_1': off[-1] = min(1., (j - 4) / 4)
        elif s == 'recurrent_1': off[-1] = float((j - 5) % 4 < 2)
        elif s == 'variance_1.5': f = 1.5; off = (1 - f) * th
    return f, off
NLAB = [5, 10, 20, 100]; SEEDS = range(5)
rows = []
for ti, tgt in enumerate(good):
    donors = {s: rows_of(s, range(12)) for s in good if s != tgt}
    pub = ss_math.plain(donors)
    mu, sd = np.array(pub['mean']), np.array(pub['sd']); thT = np.array(pub['model']); s2 = pub['noise']; nu0 = pub['nu0']
    Sig = np.diag(pub['prior_diag']); Q = np.diag(pub['drift_diag'])
    st = []
    for s, a in donors.items():
        Z = Zf(a[:, :8], mu, sd); y = a[:, D]; st.append((Z.T @ Z, Z.T @ y, float(y @ y), len(y)))
    beta, s2r, Tr = reml_prior(st)
    for seed in SEEDS:
        for nl in NLAB:
            rg = np.random.default_rng(1000 * seed + 10 * ti + nl)
            months = list(range(12, 24)); Zm = {m: Zf(data[(tgt, m)], mu, sd) for m in months}
            lab = {m: rg.choice(len(data[(tgt, m)]), nl, replace=False) for m in months}
            for sc in SCEN:
                V = {'KF-site (SecFed)': (thT, Sig, 'pop', s2), 'KF-site, Q=0': (thT, Sig, 'zero', s2),
                     'DLMM prior, Q=0': (beta, np.diag(Tr), 'zero', s2r), 'DLMM prior + SecFed Q': (beta, np.diag(Tr), 'pop', s2r),
                     'Target-only adaptive-Q KF': (thT, Sig, 'adapt', s2)}
                state = {k: [v[0].copy(), v[1].copy(), nu0 * v[3], 0, np.zeros(P), 0] for k, v in V.items()}
                for j, m in enumerate(months):
                    f, off = shift(sc, j, thT)
                    Zt = Zm[m]; yt = f * data[(tgt, m)][:, D] + Zt @ off
                    Zl, yl = Zt[lab[m]], yt[lab[m]]
                    for k, (m0, P0, qm, s2p) in V.items():
                        th, Pm, S, ns, Qacc, nq = state[k]; sk = max(S / (nu0 + ns), 0.1 * s2p)
                        sdp = np.sqrt(np.einsum('ij,jk,ik->i', Zt, Pm, Zt) + sk); err = yt - Zt @ th
                        rows.append(dict(target=tgt, seed=seed, nlab=nl, scenario=sc, j=j, method=k, rmse=float(np.sqrt(np.mean(err ** 2))),
                                         cover=float(np.mean(np.abs(err) <= 1.6449 * sdp))))
                        e = yl - Zl @ th; hq = np.einsum('ij,jk,ik->i', Zl, Pm, Zl)
                        Pi = np.linalg.inv(Pm); Pn = np.linalg.inv(Pi + Zl.T @ Zl / sk); thn = Pn @ (Pi @ th + Zl.T @ yl / sk)
                        if qm == 'pop': Qn = Q
                        elif qm == 'zero': Qn = np.zeros((P, P))
                        else: Qacc = Qacc + (thn - th) ** 2; nq += 1; Qn = np.diag(np.maximum(Qacc / nq, 1e-8))
                        state[k] = [thn, Pn + Qn, S + float(np.sum(e ** 2 - hq)), ns + nl, Qacc, nq]
R = pd.DataFrame(rows)
R.to_csv(os.path.join(SCRATCH, 'v2_scen_rows.csv.gz'), index=False)
# check: KF-site at the paper's cells (offset 0/0.3/1 via none/abrupt, 20/100 labels) must equal the published sampled table
chk = R[R.method == 'KF-site (SecFed)'].groupby(['scenario', 'nlab']).rmse.mean().unstack()
print(chk.round(4).to_string())
# ---- summary and sign tests (recorded cell 10) ----
import os, numpy as np, pandas as pd
from scipy.stats import binomtest
R = pd.read_csv(os.path.join(SCRATCH, 'v2_scen_rows.csv.gz'))
KF = 'KF-site (SecFed)'; COMP = ['KF-site, Q=0', 'DLMM prior, Q=0', 'DLMM prior + SecFed Q', 'Target-only adaptive-Q KF']
SC = ['none', 'abrupt_0.3', 'abrupt_1', 'ramp_1', 'recurrent_1', 'variance_1.5']
NAMES = dict(zip(SC, ['None', 'Abrupt 0.3', 'Abrupt 1', 'Progressive', 'Recurrent', 'Residual x1.5']))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj
def compare(df, window):
    site = df.groupby(['scenario', 'nlab', 'target', 'method']).rmse.mean().unstack('method')
    out = []
    for (sc, nl), g in site.groupby(level=[0, 1]):
        for c in COMP:
            d = g[c] - g[KF]; w = int((d > 0).sum()); mk, mc = g[KF].mean(), g[c].mean()
            out.append(dict(window=window, scenario=NAMES[sc], labels=nl, comparator=c, rmse_kf=mk, rmse_comp=mc,
                            gain_pct=100 * (mc - mk) / mc, kf_wins=w, p=binomtest(w, 15, .5).pvalue))
    o = pd.DataFrame(out); o['p_holm'] = np.nan
    for c in COMP:
        msk = o.comparator == c; o.loc[msk, 'p_holm'] = holm(o.loc[msk, 'p'])
    return o
allm = compare(R, 'all 12 months')
early = compare(R[R.j.isin([0, 1, 2])], 'first 3 test months')
post = compare(R[R.j.isin([5, 6, 7])], 'first 3 months after change')
T = pd.concat([allm, early, post]); T.to_csv('baselines/v2_scenario_baselines.csv', index=False)
pd.set_option('display.width', 220)
for win, t in [('ALL MONTHS', allm), ('FIRST 3 TEST MONTHS', early), ('FIRST 3 MONTHS AFTER CHANGE', post)]:
    print('==', win)
    pv = t.pivot_table(index=['scenario', 'labels'], columns='comparator', values='gain_pct').round(2)
    wv = t.pivot_table(index=['scenario', 'labels'], columns='comparator', values='kf_wins')
    sig = t.pivot_table(index=['scenario', 'labels'], columns='comparator', values='p_holm')
    print((pv.astype(str) + ' (' + wv.astype(int).astype(str) + ('*' * 1) + ')').where(sig < .05, pv.astype(str) + ' (' + wv.astype(int).astype(str) + ')').reindex(columns=COMP).to_string())
# coverage of the 90% interval, all months, KF-site vs adaptive-Q (site-average range)
cv = R[R.method.isin([KF, 'Target-only adaptive-Q KF'])].groupby(['method', 'target']).cover.mean().unstack(0)
print('coverage site-average range:', {k: (round(cv[k].min() * 100, 2), round(cv[k].max() * 100, 2)) for k in cv.columns})
# early-month aggregate: donor Q vs target-only Q, budgets 5/10/20, months 1-3 and post-change 1-3
for name, t in [('early', early), ('post', post)]:
    s = t[(t.comparator == 'Target-only adaptive-Q KF') & (t.labels <= 20)]
    print(name, 'donorQ vs targetQ, labels<=20: gain range', round(s.gain_pct.min(), 2), 'to', round(s.gain_pct.max(), 2), '| cells with Holm p<0.05 favourable:', int(((s.p_holm < .05) & (s.kf_wins > 7)).sum()), 'unfavourable:', int(((s.p_holm < .05) & (s.kf_wins < 8)).sum()), 'of', len(s))