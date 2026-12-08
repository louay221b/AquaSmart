"""Locally adaptive proximal personalization for a joining site (exploratory, plaintext).
lambda_k = lmax / ((1 + n/n0) * (1 + d_k)),  d_k = max(0, (MSE_reg - LOO_loc) / (LOO_loc + eps)),
MSE_reg: error of the regional twin on the site's n training observations; LOO_loc: leave-one-out
MSE of local ridge on the same observations. (lmax, n0) are tuned by an inner leave-one-site-out
on the other sites' TRAINING rows only (held-out site and all test data never used).
Baselines: regional twin (lambda=inf), local ridge (0), fixed lambda (frozen V5/V6 common value),
local-LOO-selected lambda_k (validation-driven selection analogue)."""
import sys, json, argparse, itertools
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_scarcity as rs
import twin_coldstart as tc
a, f, r, bdg, v5 = rs.a, rs.f, rs.r, rs.bdg, rs.v5
LMAX = [0.01, 0.1, 1, 10, 100, 1000]; N0 = [5, 20, 50, 200]; EPS = 1e-8
LGRID = [0, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]
GRID = list(itertools.product(LMAX, N0))

def Z_(X): return np.c_[X, np.ones(len(X))]

def prox(Z, y, w, alpha, lam):
    p = Z.shape[1]; R = np.eye(p); R[-1, -1] = 0
    return np.linalg.solve(Z.T @ Z / len(y) + alpha * R + lam * np.eye(p), Z.T @ y / len(y) + lam * w)

def loo_mse(Z, y, w, alpha, lam):
    n = len(y); e = np.empty(n)
    for i in range(n):
        m = np.arange(n) != i
        t = prox(Z[m], y[m], w, alpha, lam) if (lam > 0 or n > 1) else w
        e[i] = Z[i] @ t - y[i]
    return float(np.mean(e * e))

def lam_rule(n, d, lmax, n0): return lmax / ((1 + n / n0) * (1 + d))

def feats(Z, y, w, alpha):
    mse_reg = float(np.mean((Z @ w - y) ** 2)); l = loo_mse(Z, y, w, alpha, 0.0)
    return max(0.0, (mse_reg - l) / (l + EPS))

def cv_lambda(Z, y, w, alpha):
    best = None
    for lam in LGRID:
        s = loo_mse(Z, y, w, alpha, lam)
        if best is None or s < best[0]: best = (s, lam)
    s_reg = float(np.mean((Z @ w - y) ** 2))   # regional twin (lambda = inf) scored on its own fit to local data
    return ('inf', None) if s_reg <= best[0] else ('cv', best[1])

def models(Z, y, w, rec, d, lmax, n0):
    alpha, _ = rec['local_common']; lam_fixed = rec['proximal_common'][1]
    out = {'regional': w, 'local': prox(Z, y, w, alpha, 0.0), 'fixed': prox(Z, y, w, alpha, lam_fixed)}
    kind, lam = cv_lambda(Z, y, w, alpha); out['loo_sel'] = w if kind == 'inf' else prox(Z, y, w, alpha, lam)
    lk = lam_rule(len(y), d, lmax, n0); out['rule'] = prox(Z, y, w, alpha, lk); out['_lam_rule'] = lk
    return out

def load(dataset, data_dir, original):
    if dataset == 'aquaculture':
        pairs = tc.prep(data_dir, original); raw = {}
        for s, (tr, te) in sorted(pairs.items()):
            g = lambda df: df.groupby('interval', sort=False).agg({**{c: 'mean' for c in a.FE}, a.TARGET: 'first'}).reset_index()
            raw[s] = (g(tr), g(te))
        fb = pd.concat([x[0].nitrate for x in raw.values()]).median()
        def arr(df): return (df[a.FE].assign(nitrate=df.nitrate.fillna(df.nitrate.median() if df.nitrate.notna().any() else fb)).to_numpy(float), np.log1p(df[a.TARGET].to_numpy(float)))
        return {s: (*arr(v[0]), *arr(v[1])) for s, v in raw.items()}, None
    audit = original['audit']; names = audit['eligible_for_training']
    samples, moments, counts = bdg.collect(data_dir, audit, [0, 1, 2, 3, 4], 'test')
    return {'names': names, 'samples': samples}, moments

def run(dataset, data_dir, out):
    src = rs.MANIFESTS[dataset]; original = rs.read_original(dataset, src); plan = rs.build_plan(dataset, src)
    caps = tc.N_AQ if dataset == 'aquaculture' else tc.N_BD
    data, moments = load(dataset, data_dir, original); rows = []
    for rec in plan['frozen_models']:
        seed = rec['seed']
        rec = dict(rec); man = json.loads(Path(rs.MANIFESTS[dataset]).read_text())['runs']; rec['proximal_common'] = [x for x in man if x['seed'] == seed][0]['proximal_common']
        if dataset == 'aquaculture': sites = sorted(data); train = lambda s: (data[s][0], data[s][1])
        else:
            sites = data['names']
            with bdg.dimension(): pass
            train = lambda s: (data['samples'][(seed, s, 'train')][:, :bdg.D], data['samples'][(seed, s, 'train')][:, bdg.D])
        def region(ss):
            x = np.vstack([train(s)[0] for s in ss]); mu = x.mean(0); sd = x.std(0) + (1e-9 if dataset == 'aquaculture' else 0); sd = np.where(sd < 1e-8, 1., sd)
            S = {s: (((train(s)[0] - mu) / sd, train(s)[1]),) * 2 for s in ss}
            return f.global_fit(S, rec['global_config'], seed, mode='plain')['w'], mu, sd
        ctx = bdg.dimension() if dataset == 'bdg2' else None
        if ctx: ctx.__enter__()
        for j in sites:
            others = [s for s in sites if s != j]; w, mu, sd = region(others)
            # inner tuning on training rows of the other sites
            alpha = rec['local_common'][0]; err = np.zeros(len(GRID)); cnt = 0
            for i in others:
                wi, mi, si = region([s for s in others if s != i]); Xi, yi = train(i)
                for n in caps:
                    ix = rs.nested_indices(len(yi), n, seed, i); rest = np.setdiff1d(np.arange(len(yi)), ix)
                    if len(rest) < 5: continue
                    Zl = Z_((Xi[ix] - mi) / si); yl = yi[ix]; Zh = Z_((Xi[rest] - mi) / si); yh = yi[rest]
                    d = feats(Zl, yl, wi, alpha)
                    for g, (lm, n0) in enumerate(GRID):
                        t = prox(Zl, yl, wi, alpha, lam_rule(n, d, lm, n0)); err[g] += np.sqrt(np.mean((Zh @ t - yh) ** 2))
                    cnt += 1
            lm, n0 = GRID[int(np.argmin(err))]
            Xj, yj = train(j)
            for n in caps:
                ix = rs.nested_indices(len(yj), n, seed, j); Zl = Z_((Xj[ix] - mu) / sd); yl = yj[ix]
                d = feats(Zl, yl, w, alpha); m = models(Zl, yl, w, rec, d, lm, n0); lamr = m.pop('_lam_rule')
                if dataset == 'aquaculture':
                    Zt = Z_((data[j][2] - mu) / sd); yt = data[j][3]; sc = {k: float(np.sqrt(np.mean((Zt @ v - yt) ** 2))) for k, v in m.items()}
                else:
                    sc = {k: bdg.moment_scores({j: v}, moments, mu, sd)['per_site'][j] for k, v in m.items()}
                rows.append(dict(seed=seed, site=j, n=n, d=d, lam_rule=lamr, lmax=lm, n0=n0, **sc))
        if ctx: ctx.__exit__(None, None, None)
        print(dataset, 'seed', seed, 'done', flush=True)
    Path(out).write_text(json.dumps(rows)); print('saved', out, len(rows))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', required=True); ap.add_argument('--dataset-dir', type=Path, required=True); ap.add_argument('--out', required=True)
    A = ap.parse_args(); run(A.dataset, A.dataset_dir, A.out)
