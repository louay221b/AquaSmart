"""Leakage comparison: site attributes recoverable from per-site summaries (exact and with observation-level DP noise) vs from SecFed's sums (mainRihabV2 Sect. 4.5).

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

# ---- leakage (recorded cell 14) ----
import pickle, numpy as np, pandas as pd, os
good, data = pickle.load(open(CACHE, 'rb'))
# columns: airTemperature, dewTemperature, windSpeed, sin(hour), cos(hour), weekend, log(floor area m2), log1p(kWh)
ATTR = {'mean air temperature (C)': lambda a: a[:, 0].mean(), 'mean log floor area': lambda a: a[:, 6].mean(), 'mean log1p(kWh)': lambda a: a[:, 7].mean()}
site = {s: np.vstack([data[(s, m)] for m in range(12)]) for s in good}
truth = pd.DataFrame({k: {s: f(site[s]) for s in good} for k, f in ATTR.items()})
pool = np.vstack(list(site.values())); mu = pool[:, :7].mean(0); sd = pool[:, :7].std(0)
B, Y, OFF = 6.0, 5.0, 5.0
def dp_sigma(n, eps, delta=1e-5):
    L = np.log(1 / delta); rho = (np.sqrt(L + eps) - np.sqrt(L)) ** 2
    return 2 * (B ** 2 + Y ** 2) / n / np.sqrt(2 * rho)
def recover(s, eps, rng):
    """Observer of one site's monthly summaries g = n^-1 sum u u^T, u=(clipped standardized z incl. intercept, clipped centered y);
    eps=None: exact summaries (as a one-shot mixed model receives them); else Gaussian noise for observation-level (eps,1e-5)-DP."""
    est = {k: 0.0 for k in ATTR}; N = 0
    for m in range(12):
        a = data[(s, m)]; n = len(a)
        z = np.c_[(a[:, :7] - mu) / sd, np.ones(n)]; c = np.minimum(1, B / np.linalg.norm(z, axis=1)); z = z * c[:, None]
        yc = np.clip(a[:, 7] - OFF, -Y, Y); u = np.c_[z, yc]; G = u.T @ u / n
        if eps is not None:
            E = rng.normal(0, dp_sigma(n, eps), G.shape); E = np.triu(E); E = E + np.triu(E, 1).T
            E[np.triu_indices(9, 1)] /= np.sqrt(2); E = np.triu(E) + np.triu(E, 1).T   # off-diagonals carry sqrt(2)-weighted noise
            G = G + E
        ic = G[7, 7]   # mean squared clipped intercept; ratio-of-means estimators below
        est['mean air temperature (C)'] += n * (G[7, 0] / ic * sd[0] + mu[0])
        est['mean log floor area'] += n * (G[7, 6] / ic * sd[6] + mu[6])
        est['mean log1p(kWh)'] += n * (G[7, 8] / ic + OFF); N += n
    return {k: v / N for k, v in est.items()}
rng = np.random.default_rng(7)
rows = []
for label, eps in [('per-site summaries, exact', None), ('per-site summaries, DP eps=1', 1.0), ('per-site summaries, DP eps=0.1', 0.1)]:
    rec = pd.DataFrame({s: recover(s, eps, rng) for s in good}).T
    for k in ATTR:
        rows.append(dict(release=label, attribute=k, median_abs_error=float(np.median(np.abs(rec[k] - truth[k]))), max_abs_error=float(np.max(np.abs(rec[k] - truth[k])))))
    # re-identification: match each recovered (temperature, floor area) profile to the true site table
    T = truth[['mean air temperature (C)', 'mean log floor area']].values; R_ = rec[['mean air temperature (C)', 'mean log floor area']].values; sc = T.std(0)
    hits = sum(int(np.argmin((((T - r) / sc) ** 2).sum(1)) == i) for i, r in enumerate(R_))
    rows.append(dict(release=label, attribute='sites re-identified from (temperature, floor area)', median_abs_error=np.nan, max_abs_error=np.nan, value=f'{hits}/15'))
# SecFed: only sums over all donors -> every site's best estimate is the population mean
popm = {k: f(pool) for k, f in ATTR.items()}
for k in ATTR:
    err = np.abs(truth[k] - popm[k]); rows.append(dict(release='SecFed sums only', attribute=k, median_abs_error=float(np.median(err)), max_abs_error=float(np.max(err))))
rows.append(dict(release='SecFed sums only', attribute='sites re-identified from (temperature, floor area)', median_abs_error=np.nan, max_abs_error=np.nan, value='1/15 expected (no per-site values)'))
L = pd.DataFrame(rows); os.makedirs('leakage', exist_ok=True); L.to_csv('leakage/per_site_vs_sums.csv', index=False)
pd.set_option('display.width', 200); print(L.round(4).to_string(index=False))
print('between-site spread (sd) of attributes:', truth.std().round(3).to_dict())