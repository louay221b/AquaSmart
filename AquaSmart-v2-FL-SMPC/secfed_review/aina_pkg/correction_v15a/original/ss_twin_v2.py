"""State-space population twin, experiment 2 (BDG2, donor-only). Builds on ss_twin_pilot.py.

New components
  Per-site noise: fleet prior on site noise sigma_k^2 ~ scaled-inv-chi2(nu0, s2bar) with s2bar = mean_k sigma_k^2 and
    nu0 = 4 + 2 s2bar^2 / Var_k(sigma_k^2), both from sums of (sigma_k^2, sigma_k^4) in the hyperparameter round.
    Online at the target: S = nu0*s2bar + sum_i (e_i^2 - z_i' P z_i) over labelled rows seen so far, using the predicted
    state of the month the row arrived; sigma_k^2 = max(S / (nu0 + n_seen), 0.1*s2bar). The value before the current month is
    used for the innovation test, the intervals and the update of the current month.
  Private regional statistics (R1): rows clipped to norm B=6, labels clipped to 5 +/- 5, Gaussian noise on each released entry
    of (A, b) (upper triangle of A), record-level rho-zCDP, (eps, delta=1e-5). Theta_T is computed from the noised sums.
  Hyperparameter round (R2: Sigma diag, Q diag, sigma^2 moments): no DP guarantee (worst-case record sensitivity is too large,
    see paper); robustness tested with multiplicative log-normal noise exp(s*N(0,1)) on every released hyperparameter.

PRE-SPECIFIED CRITERIA (fixed before running)
  A1 (monitor validity with per-site noise): with no shift, pooled run-level false-alarm rate <= 10% AND every target's
      run-level false-alarm rate <= 50% (10 runs per target).
  A2 (no accuracy loss): mean RMSE of KF-site within +1% of KF-global in each of the 6 cells (shift x labels).
  Privacy and robustness configurations are reported without a criterion.
"""
import numpy as np, pickle, pandas as pd, math, sys
good, data = pickle.load(open('bdg2_cache.pkl', 'rb')); D = 7; P = D + 1; ALPHA = 0.1
R = np.eye(P); R[-1, -1] = 0; iu = np.triu_indices(P)
SEEDS = range(5); NLAB = [20, 100]; SHIFTS = [0.0, 0.3, 1.0]; SHIFT_M = 17; ZCRIT = 3.0; Z90 = 1.6449
B, YC, YB, DELTA = 6.0, 5.0, 5.0, 1e-5
def Zf(a, mu, sd): return np.column_stack(((a[:, :D] - mu) / sd, np.ones(len(a))))
def sym(v): M = np.zeros((P, P)); M[iu] = v; return M + M.T - np.diag(np.diag(M))
def rho_of(eps): L = math.log(1 / DELTA); return (math.sqrt(L + eps) - math.sqrt(L)) ** 2

CACHE = {}
def local_stats(donors):
    key = tuple(donors)
    if key in CACHE: return CACHE[key]
    allx = np.vstack([data[(s, m)][:, :D] for s in donors for m in range(12)]); mu = allx.mean(0); sd = allx.std(0)
    st = {}
    for s in donors:
        for m in range(12):
            a = data[(s, m)]; Z = Zf(a, mu, sd); y = a[:, D]; n = len(y)
            A = Z.T @ Z; Ari = np.linalg.inv(A + n * ALPHA * R); th = Ari @ (Z.T @ y)
            nr = np.linalg.norm(Z, axis=1); Zc = Z * np.minimum(1, B / nr)[:, None]; yc = np.clip(y - YC, -YB, YB)
            st[(s, m)] = dict(n=n, th=th, S=Ari @ A @ Ari, rss=float(np.sum((y - Z @ th) ** 2)), dof=n - P,
                              Ac=Zc.T @ Zc, bc=Zc.T @ yc)
    CACHE[key] = (mu, sd, st); return CACHE[key]

def release(donors, eps=None, r2noise=0.0, rng=None):
    mu, sd, st = local_stats(donors); K = len(donors)
    A = sum(v['Ac'] for v in st.values()); b = sum(v['bc'] for v in st.values()); N = sum(v['n'] for v in st.values())
    if eps is not None:
        sig = math.sqrt(B ** 4 + B ** 2 * YB ** 2) / math.sqrt(2 * rho_of(eps))
        A = sym(A[iu] + rng.normal(0, sig, len(iu[0]))); b = b + rng.normal(0, sig, P)
        w, V = np.linalg.eigh(A); A = (V * np.maximum(w, 0)) @ V.T
    thT = np.linalg.solve(A / N + ALPHA * R, b / N); thT[-1] += YC
    s2k = {s: sum(st[(s, m)]['rss'] for m in range(12)) / sum(st[(s, m)]['dof'] for m in range(12)) for s in donors}
    s2 = float(np.mean(list(s2k.values()))); var2 = float(np.mean([v ** 2 for v in s2k.values()]) - s2 ** 2)
    Md = sum(np.diag(np.outer(st[(s, m)]['th'] - thT, st[(s, m)]['th'] - thT) - s2 * st[(s, m)]['S']) for s in donors for m in range(12)) / (12 * K)
    Dd = sum(np.diag(np.outer(st[(s, m)]['th'] - st[(s, m - 1)]['th'], st[(s, m)]['th'] - st[(s, m - 1)]['th'])
                     - s2 * (st[(s, m)]['S'] + st[(s, m - 1)]['S'])) for s in donors for m in range(1, 12)) / (11 * K)
    Sig = np.maximum(Md, 1e-8); Q = np.maximum(Dd, 1e-8)
    if r2noise > 0:
        f = lambda x: x * np.exp(r2noise * rng.normal(size=np.shape(x)))
        Sig, Q, s2, var2 = f(Sig), f(Q), float(f(s2)), float(f(max(var2, 1e-8)))
    nu0 = max(4 + 2 * s2 ** 2 / max(var2, 1e-12), 5.0)
    return dict(mu=mu, sd=sd, thT=thT, s2=s2, nu0=nu0, Sig=np.diag(Sig), Q=np.diag(Q))

def ridge(Z, y, lam=0.0, prior=None):
    n = len(y); prior = np.zeros(P) if prior is None else prior
    return np.linalg.solve(Z.T @ Z / n + ALPHA * R + lam * np.eye(P), Z.T @ y / n + lam * prior)

def run(cfg, baselines=False):
    rows, mon, cov = [], [], []
    for ti, tgt in enumerate(good):
        donors = [s for s in good if s != tgt]
        for seed in SEEDS:
            rgp = np.random.default_rng(777 + 31 * seed + ti)
            hp = release(donors, cfg.get('eps'), cfg.get('r2', 0.0), rgp)
            mu, sd, thT, s2, nu0, Sig, Q = hp['mu'], hp['sd'], hp['thT'], hp['s2'], hp['nu0'], hp['Sig'], hp['Q']
            for nl in NLAB:
                rg = np.random.default_rng(1000 * seed + 10 * ti + nl)   # same label draws as the pilot
                months = list(range(12, 24)); Zm = {m: Zf(data[(tgt, m)], mu, sd) for m in months}
                labidx = {m: rg.choice(len(data[(tgt, m)]), nl, replace=False) for m in months}
                for delta in SHIFTS:
                    ym = {m: data[(tgt, m)][:, D] + (delta if m >= SHIFT_M else 0.0) for m in months}
                    variants = {'KF-site': (1, True), 'KF-global': (1, False), 'KF-site, Q=0': (0, True)} if baselines else {'KF-site': (1, True)}
                    state = {k: [thT.copy(), Sig.copy(), nu0 * s2, 0] for k in variants}
                    hZ, hy = [], []
                    for t in months:
                        Zt, yt = Zm[t], ym[t]; Zl, yl = Zt[labidx[t]], yt[labidx[t]]
                        preds = {}
                        if baselines:
                            preds['Stale regional'] = thT
                            for W, nm in [(1, 'Local ridge, last month'), (3, 'Local ridge, last 3 months'), (99, 'Local ridge, all labels')]:
                                preds[nm] = ridge(np.vstack(hZ[-W:]), np.concatenate(hy[-W:])) if hZ else thT
                            for W, nm in [(3, 'Proximal lam=1, last 3 months'), (99, 'Proximal lam=1, all labels')]:
                                preds[nm] = ridge(np.vstack(hZ[-W:]), np.concatenate(hy[-W:]), 1.0, thT) if hZ else thT
                        for k, (qs, site) in variants.items():
                            th, Pm, S, ns = state[k]; sk = max(S / (nu0 + ns), 0.1 * s2) if site else s2
                            preds[k] = th
                            if k == 'KF-site' or k == 'KF-global':
                                sdp = np.sqrt(np.einsum('ij,jk,ik->i', Zt, Pm, Zt) + sk)
                                cov.append(dict(variant=k, target=tgt, seed=seed, nlab=nl, delta=delta, month=t + 1,
                                                cover=float(np.mean(np.abs(yt - Zt @ th) <= Z90 * sdp)), width=float(np.mean(2 * Z90 * sdp))))
                                zb = Zl.mean(0); z = float(np.mean(yl - Zl @ th)) / math.sqrt(zb @ Pm @ zb + sk / nl)
                                mon.append(dict(variant=k, target=tgt, seed=seed, nlab=nl, delta=delta, month=t + 1, z=z, alarm=abs(z) > ZCRIT))
                            e = yl - Zl @ th; hq = np.einsum('ij,jk,ik->i', Zl, Pm, Zl)
                            Pi = np.linalg.inv(Pm); Pn = np.linalg.inv(Pi + Zl.T @ Zl / sk); thn = Pn @ (Pi @ th + Zl.T @ yl / sk)
                            state[k] = [thn, Pn + qs * Q, S + float(np.sum(e ** 2 - hq)), ns + nl]
                        for k, w in preds.items():
                            rows.append(dict(target=tgt, seed=seed, nlab=nl, delta=delta, month=t + 1, method=k,
                                             rmse=float(np.sqrt(np.mean((Zt @ w - yt) ** 2)))))
                        hZ.append(Zl); hy.append(yl)
    return pd.DataFrame(rows), pd.DataFrame(mon), pd.DataFrame(cov)

def summarize(name, df, M, C, variant='KF-site'):
    out = {}
    for (dl, nl), g in df[df.method == variant].groupby(['delta', 'nlab']): out['rmse_%g_%d' % (dl, nl)] = g.rmse.mean()
    m = M[M.variant == variant]
    fa = m[m.delta == 0].groupby(['target', 'nlab', 'seed']).alarm.any()
    out['fa_pooled'] = fa.mean(); out['fa_max_target'] = fa.groupby('target').mean().max()
    for dl in [0.3, 1.0]:
        for nl in NLAB:
            post = m[(m.delta == dl) & (m.nlab == nl) & (m.month >= SHIFT_M + 1)]
            out['det_%g_%d' % (dl, nl)] = post.groupby(['target', 'seed']).alarm.any().mean()
    c = C[(C.variant == variant) & (C.delta == 0)]
    out['cover'] = c.cover.mean(); pc = c.groupby('target').cover.mean(); out['cover_min'] = pc.min(); out['cover_max'] = pc.max()
    out['width'] = c.width.mean()
    return pd.Series(out, name=name)

if __name__ == '__main__':
    pd.set_option('display.width', 250)
    df, M, C = run({}, baselines=True)
    df.to_csv('ss2_rmse.csv', index=False); M.to_csv('ss2_monitor.csv', index=False); C.to_csv('ss2_cover.csv', index=False)
    t = df.groupby(['delta', 'nlab', 'method']).rmse.mean().unstack(['delta', 'nlab']); print(t.round(4).to_string())
    S = pd.concat([summarize('KF-global', df, M, C, 'KF-global'), summarize('KF-site', df, M, C, 'KF-site')], axis=1)
    print(S.round(4).to_string())
    fa = M[(M.variant == 'KF-site') & (M.delta == 0)].groupby(['target', 'nlab', 'seed']).alarm.any().groupby('target').mean()
    print('KF-site per-target run-level FA:', fa[fa > 0].round(2).to_dict())
    a1 = S.loc['fa_pooled', 'KF-site'] <= 0.10 and S.loc['fa_max_target', 'KF-site'] <= 0.50
    a2 = all(t.loc['KF-site', c] <= 1.01 * t.loc['KF-global', c] for c in t.columns)
    print('A1', 'PASS' if a1 else 'FAIL', '| A2', 'PASS' if a2 else 'FAIL')
    base = [m for m in t.index if not m.startswith('KF')]
    for c in t.columns:
        bb = t.loc[base, c].idxmin()
        p = df[(df.delta == c[0]) & (df.nlab == c[1])].groupby(['target', 'method']).rmse.mean().unstack()
        print('  cell %s: KF-site %.4f vs best baseline %s %.4f (%+.2f%%), wins %d/15; vs KF-site Q=0 %+.2f%%' % (
            c, t.loc['KF-site', c], bb, t.loc[bb, c], 100 * (t.loc['KF-site', c] / t.loc[bb, c] - 1), (p['KF-site'] < p[bb]).sum(),
            100 * (t.loc['KF-site', c] / t.loc['KF-site, Q=0', c] - 1)))
    res = [S['KF-site'].rename('no privacy noise')]
    for name, cfg in [('R1 DP eps=2', {'eps': 2}), ('R1 DP eps=1', {'eps': 1}), ('R1 DP eps=0.5', {'eps': .5}),
                      ('R2 noise s=0.5', {'r2': .5}), ('R2 noise s=1.0', {'r2': 1.0}), ('R1 eps=1 + R2 s=0.5', {'eps': 1, 'r2': .5})]:
        d2, m2, c2 = run(cfg); res.append(summarize(name, d2, m2, c2)); print(name, 'done', flush=True)
    T = pd.concat(res, axis=1).T; T.to_csv('ss2_privacy.csv'); print(T.round(4).to_string())
