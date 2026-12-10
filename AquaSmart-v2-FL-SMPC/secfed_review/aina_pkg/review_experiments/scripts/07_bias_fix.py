"""Estimator-bias fixes on the sample: unpenalized and weakly penalized site fits, and (1+alpha)^2 inflation; RMSE and 90% coverage (mainRihabV2 Sect. 4.2).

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

# ---- alpha=0 site fits (recorded cell 11) ----
import sys, pickle, numpy as np, pandas as pd
from scipy.stats import binomtest
REPO = os.path.join(PKG, 'correction_v15c')
sys.path.insert(0, REPO)
import ss_math, ss_eval
from ss_math import design, blocks, D, P, R as RJ
good, data = pickle.load(open(CACHE, 'rb'))
def rows_of(site, months): return np.vstack([np.c_[data[(site, m)], np.full(len(data[(site, m)]), m)] for m in months])
def local_alpha(rows, mu, sd, a_site):
    st = []
    for a in blocks(rows, range(12)):
        Z = design(a, mu, sd); y = a[:, D]; n = len(y); A = Z.T @ Z
        inv = np.linalg.inv(A + n * a_site * RJ + 1e-10 * np.eye(P)); th = inv @ (Z.T @ y)
        Zc = Z * np.minimum(1, 6 / np.linalg.norm(Z, axis=1))[:, None]; yc = np.clip(y - 5, -5, 5)
        st.append(dict(n=n, th=th, S=inv @ A @ inv, rss=float(np.sum((y - Z @ th) ** 2)), dof=n - P, Ac=Zc.T @ Zc, bc=Zc.T @ yc))
    return st
def plain_alpha(rows, a_site):   # identical to ss_math.plain except the penalty of the monthly site fits
    pool = np.vstack(list(rows.values())); N = len(pool); K = len(rows); mu = pool[:, :D].mean(0); sd = pool[:, :D].std(0)
    st = [local_alpha(a, mu, sd, a_site) for a in rows.values()]
    a = sum(ss_math.r1(v, N) for v in st); b = sum(ss_math.noise(v, K) for v in st)
    c = sum(ss_math.r2(v, ss_math.model(a), ss_math.decode_noise(b)[0], K) for v in st)
    return ss_math.result(mu, sd, a, b, c)
res = {}
for tag, a_site in [('deployed (alpha=0.1)', 0.1), ('unpenalized site fits (alpha=0)', 0.0)]:
    rm, cv, pr = [], [], []
    for ti, tgt in enumerate(good):
        donors = {s: rows_of(s, range(12)) for s in good if s != tgt}
        pub = plain_alpha(donors, a_site)
        if a_site == 0.1:   # sanity: must equal the repository's own release
            ref = ss_math.plain(donors); assert np.allclose(pub['prior_diag'], ref['prior_diag']) and np.allclose(pub['drift_diag'], ref['drift_diag'])
        pr.append(dict(target=tgt, sig=np.array(pub['prior_diag']), q=np.array(pub['drift_diag'])))
        out = ss_eval.evaluate(rows_of(tgt, range(12, 24)), pub, dict(target=tgt, target_index=ti, seeds=[0, 1, 2, 3, 4]))
        rm += out['rmse']; cv += out['cover']
    res[tag] = (pd.DataFrame(rm), pd.DataFrame(cv), pr)
(a, ca, pa), (b, cb, pb) = res.values()
ratio_sig = np.mean([np.mean(y['sig'][:7] / x['sig'][:7]) for x, y in zip(pa, pb)]); ratio_q = np.mean([np.mean(y['q'][:7] / x['q'][:7]) for x, y in zip(pa, pb)])
print('mean ratio alpha0/deployed of slope entries: Sigma', round(ratio_sig, 3), ' Q', round(ratio_q, 3))
rows = []
for meth in ['KF-site', 'KF-site, Q=0']:
    ga = a[a.method == meth].groupby(['delta', 'nlab', 'target']).rmse.mean(); gb = b[b.method == meth].groupby(['delta', 'nlab', 'target']).rmse.mean()
    for (dl, nl) in sorted(set((i[0], i[1]) for i in ga.index)):
        xa, xb = ga.loc[(dl, nl)], gb.loc[(dl, nl)]; w = int((xb < xa).sum())
        rows.append(dict(method=meth, shift=dl, labels=nl, rmse_deployed=xa.mean(), rmse_alpha0=xb.mean(), change_pct=100 * (xb.mean() - xa.mean()) / xa.mean(), alpha0_wins=w, p_sign=binomtest(w, 15, .5).pvalue))
B = pd.DataFrame(rows)
cova = ca[ca.variant == 'KF-site'].groupby('target').cover.mean(); covb = cb[cb.variant == 'KF-site'].groupby('target').cover.mean()
B.to_csv('baselines/v2_alpha0_moments.csv', index=False)
print(B.round(4).to_string(index=False))
print('KF-site 90% coverage site-average range: deployed', round(cova.min() * 100, 2), '-', round(cova.max() * 100, 2), '| alpha0', round(covb.min() * 100, 2), '-', round(covb.max() * 100, 2))
print('mean coverage', round(cova.mean() * 100, 2), round(covb.mean() * 100, 2))
# ---- recorded cell 12, part 1 (constant features) ----
import numpy as np, pandas as pd
# 1) which of the 7 features are constant within a site-month (collinear with the intercept)?
const = np.zeros(7); tot = 0
for (s, m), a in data.items():
    if m < 12:
        const += (a[:, :7].std(0) < 1e-9); tot += 1
print('share of donor site-months in which each feature is constant:', np.round(const / tot, 3))

# ---- inflation and alpha=0.001 variants (recorded cell 13) ----
import numpy as np, pandas as pd
base = res['deployed (alpha=0.1)'][0]
def run_variant(make_pub):
    rm, cv, pr = [], [], []
    for ti, tgt in enumerate(good):
        donors = {s: rows_of(s, range(12)) for s in good if s != tgt}
        pub = make_pub(donors); pr.append(pub)
        out = ss_eval.evaluate(rows_of(tgt, range(12, 24)), pub, dict(target=tgt, target_index=ti, seeds=[0, 1, 2, 3, 4]))
        rm += out['rmse']; cv += out['cover']
    return pd.DataFrame(rm), pd.DataFrame(cv), pr
def inflated(donors):
    pub = ss_math.plain(donors)
    for key in ('prior_diag', 'drift_diag'):
        v = np.array(pub[key]); v[:7] *= 1.1 ** 2; pub[key] = v.tolist()
    return pub
variants = {'inflate slopes x1.21': run_variant(inflated), 'site fits alpha=0.001': run_variant(lambda d: plain_alpha(d, 0.001))}
ga = base[base.method == 'KF-site'].groupby(['delta', 'nlab', 'target']).rmse.mean()
covd = res['deployed (alpha=0.1)'][1]; covd = covd[covd.variant == 'KF-site'].groupby('target').cover.mean()
rows = []
for name, (r, c, pr) in variants.items():
    g = r[r.method == 'KF-site'].groupby(['delta', 'nlab', 'target']).rmse.mean()
    for (dl, nl) in sorted(set((i[0], i[1]) for i in ga.index)):
        xa, xc = ga.loc[(dl, nl)], g.loc[(dl, nl)]
        rows.append(dict(variant=name, shift=dl, labels=nl, rmse_deployed=xa.mean(), rmse_variant=xc.mean(), change_pct=100 * (xc.mean() - xa.mean()) / xa.mean(), variant_wins=int((xc < xa).sum())))
    cov = c[c.variant == 'KF-site'].groupby('target').cover.mean()
    print(name, '| coverage range', round(cov.min() * 100, 2), '-', round(cov.max() * 100, 2), 'mean', round(cov.mean() * 100, 2))
print('deployed | coverage range', round(covd.min() * 100, 2), '-', round(covd.max() * 100, 2), 'mean', round(covd.mean() * 100, 2))
pa = res['deployed (alpha=0.1)'][2]; p3 = variants['site fits alpha=0.001'][2]
print('alpha=0.001 / deployed, median ratio of slope entries: Sigma', round(float(np.median([np.array(y['prior_diag'][:7]) / np.array(x['sig'][:7]) for x, y in zip(pa, p3)])), 3),
      'Q', round(float(np.median([np.array(y['drift_diag'][:7]) / np.array(x['q'][:7]) for x, y in zip(pa, p3)])), 3))
V = pd.DataFrame(rows); V.to_csv('baselines/v2_bias_fix_variants.csv', index=False); print(V.round(4).to_string(index=False))