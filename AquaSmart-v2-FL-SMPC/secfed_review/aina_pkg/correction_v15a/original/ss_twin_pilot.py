"""Pilot: hierarchical state-space twin commissioned from one sum-only release (BDG2, donor-only).

Model:  y_{k,t} = Z theta_{k,t} + eps (var sigma2);  theta_{k,t} = theta_{k,t-1} + w (cov Q);  theta_{k,start} ~ N(theta_T, Sigma).
Release (donors, months 1-12, all sums):
  R1: sum_k,m A_km, b_km, n_km, RSS_km, dof_km           -> theta_T (pooled ridge), sigma2 = sum RSS / sum dof
  R2: sum_k,m M_km = (th_km - theta_T)(.)' - sigma2 A_km^-1      -> Sigma = diag clip (site-month spread)
      sum_k,m D_km = (th_km - th_k,m-1)(.)' - sigma2 (A_km^-1 + A_k,m-1^-1) -> Q = diag clip (monthly drift)
Target (unseen site) deployed at month 13; each month it receives n_lab labels. Prediction for month t uses labels of months < t only.

PRE-SPECIFIED KILL CRITERIA (fixed before running):
  K1 (drift/adaptation): in each of the 6 cells (shift none/0.3/1.0 x n_lab 20/100), the mean RMSE of KF(Q_hat) over
      months 13-24, 15 targets and 5 seeds must not exceed the best baseline (chosen in hindsight per cell) by more than 1%.
  K2 (monitoring): with no shift, the fraction of runs with any innovation alarm (|z|>3, months 13-24) must be <= 10%.
  Intervals (90% nominal) and hyperparameter-scale sensitivity are reported without a criterion.
"""
import numpy as np, pickle, pandas as pd, sys
from secagg import secure_sum
good, data = pickle.load(open('bdg2_cache.pkl', 'rb')); D = 7; P = D + 1; ALPHA = 0.1
R = np.eye(P); R[-1, -1] = 0; iu = np.triu_indices(P)
SEEDS = range(5); NLAB = [20, 100]; SHIFTS = [0.0, 0.3, 1.0]; SHIFT_M = 17   # month index 17 = month 18 (0-based), shift from 6th deployed month
ZCRIT = 3.0; Z90 = 1.6449
def Zf(a, mu, sd): return np.column_stack(((a[:, :D] - mu) / sd, np.ones(len(a))))
def sym(v): M = np.zeros((P, P)); M[iu] = v; return M + M.T - np.diag(np.diag(M))

def release(donors, secure=False):
    allx = np.vstack([data[(s, m)][:, :D] for s in donors for m in range(12)]); mu = allx.mean(0); sd = allx.std(0)
    st = {}
    for s in donors:
        for m in range(12):
            Z = Zf(data[(s, m)], mu, sd); y = data[(s, m)][:, D]; A = Z.T @ Z; b = Z.T @ y
            Ar = A + len(y) * ALPHA * R; Ari = np.linalg.inv(Ar)          # slope-penalized local ridge (log sqm is site-constant)
            th = Ari @ b; rss = float(np.sum((y - Z @ th) ** 2))
            st[(s, m)] = dict(A=A, b=b, n=len(y), th=th, rss=rss, dof=len(y) - P, Ainv=Ari @ A @ Ari)   # sandwich covariance / sigma2
    def agg(vecs):
        if secure: return np.array(secure_sum(vecs, S=10**9, M=1e7))
        return np.sum([np.array(v) for v in vecs.values()], axis=0)
    r1 = agg({i: np.concatenate([sum(st[(s, m)]['A'] for m in range(12))[iu], sum(st[(s, m)]['b'] for m in range(12)),
                                  [sum(st[(s, m)]['n'] for m in range(12)), sum(st[(s, m)]['rss'] for m in range(12)), sum(st[(s, m)]['dof'] for m in range(12))]])
              for i, s in enumerate(donors)})
    A = sym(r1[:36]); b = r1[36:44]; N = r1[44]; s2 = r1[45] / r1[46]
    thT = np.linalg.solve(A / N + ALPHA * R, b / N)
    def r2vec(s):
        Mk = sum(np.outer(st[(s, m)]['th'] - thT, st[(s, m)]['th'] - thT) - s2 * st[(s, m)]['Ainv'] for m in range(12))
        Dk = sum(np.outer(st[(s, m)]['th'] - st[(s, m - 1)]['th'], st[(s, m)]['th'] - st[(s, m - 1)]['th'])
                 - s2 * (st[(s, m)]['Ainv'] + st[(s, m - 1)]['Ainv']) for m in range(1, 12))
        return np.concatenate([Mk[iu], Dk[iu]])
    r2 = agg({i: r2vec(s) for i, s in enumerate(donors)})
    K = len(donors)
    Sig = np.diag(np.maximum(np.diag(sym(r2[:36])) / (12 * K), 1e-8))
    Q = np.diag(np.maximum(np.diag(sym(r2[36:])) / (11 * K), 1e-8))
    return dict(mu=mu, sd=sd, thT=thT, s2=s2, Sig=Sig, Q=Q)

def ridge(Z, y, lam=0.0, prior=None):
    n = len(y); prior = np.zeros(P) if prior is None else prior
    return np.linalg.solve(Z.T @ Z / n + ALPHA * R + lam * np.eye(P), Z.T @ y / n + lam * prior)

if __name__ == '__main__':
    # secure-release check for one target
    d0 = [s for s in good if s != good[0]]
    hp, hs = release(d0, False), release(d0, True)
    print('secure vs plain release: thT %.1e  Sigma %.1e  Q %.1e  s2 %.1e' % tuple(
        np.max(np.abs(hp[k] - hs[k])) for k in ['thT', 'Sig', 'Q', 's2']))
    rows = []; mon = []; cov = []
    for ti, tgt in enumerate(good):
        donors = [s for s in good if s != tgt]; hp = release(donors)
        mu, sd, thT, s2, Sig, Q = hp['mu'], hp['sd'], hp['thT'], hp['s2'], hp['Sig'], hp['Q']
        if ti == 0: print('Sigma diag', np.round(np.diag(Sig), 4), '\nQ diag', np.round(np.diag(Q), 5), '\nsigma2 %.4f' % s2)
        for seed in SEEDS:
            for nl in NLAB:
                rg = np.random.default_rng(1000 * seed + 10 * ti + nl)
                months = list(range(12, 24))
                Zm = {m: Zf(data[(tgt, m)], mu, sd) for m in months}
                labidx = {m: rg.choice(len(data[(tgt, m)]), nl, replace=False) for m in months}
                for delta in SHIFTS:
                    ym = {m: data[(tgt, m)][:, D] + (delta if m >= SHIFT_M else 0.0) for m in months}
                    # Kalman variants: name -> (Q scale, Sigma scale)
                    kf = {'KF': (1, 1), 'KF_Q0 (EB expanding)': (0, 1), 'KF_Qx0.25': (.25, 1), 'KF_Qx4': (4, 1), 'KF_Sx0.25': (1, .25), 'KF_Sx4': (1, 4)}
                    state = {k: [thT.copy(), Sig * v[1]] for k, v in kf.items()}
                    hist_Z, hist_y = [], []
                    alarms = 0
                    for t in months:
                        Zt, yt = Zm[t], ym[t]; Zl, yl = Zt[labidx[t]], yt[labidx[t]]
                        preds = {'Stale regional': thT}
                        for W, nm in [(1, 'Local ridge, last month'), (3, 'Local ridge, last 3 months'), (99, 'Local ridge, all labels')]:
                            if hist_Z:
                                Zh = np.vstack(hist_Z[-W:]); yh = np.concatenate(hist_y[-W:]); preds[nm] = ridge(Zh, yh)
                            else: preds[nm] = thT
                        for W, nm in [(3, 'Proximal lam=1, last 3 months'), (99, 'Proximal lam=1, all labels')]:
                            if hist_Z:
                                Zh = np.vstack(hist_Z[-W:]); yh = np.concatenate(hist_y[-W:]); preds[nm] = ridge(Zh, yh, 1.0, thT)
                            else: preds[nm] = thT
                        for k in kf: preds[k] = state[k][0]
                        for k, w in preds.items():
                            rows.append(dict(target=tgt, seed=seed, nlab=nl, delta=delta, month=t + 1, method=k,
                                             rmse=float(np.sqrt(np.mean((Zt @ w - yt) ** 2)))))
                        # intervals + innovation monitor from the proposed KF (before update)
                        th, Pm = state['KF']
                        sdp = np.sqrt(np.einsum('ij,jk,ik->i', Zt, Pm, Zt) + s2)
                        cov.append(dict(target=tgt, seed=seed, nlab=nl, delta=delta, month=t + 1,
                                        cover=float(np.mean(np.abs(yt - Zt @ th) <= Z90 * sdp)), width=float(np.mean(2 * Z90 * sdp))))
                        zb = Zl.mean(0); r = float(np.mean(yl - Zl @ th)); v = float(zb @ Pm @ zb + s2 / nl)
                        z = r / np.sqrt(v); alarms += abs(z) > ZCRIT
                        mon.append(dict(target=tgt, seed=seed, nlab=nl, delta=delta, month=t + 1, z=z, alarm=abs(z) > ZCRIT))
                        # update all KF variants with this month's labels, then predict
                        for k, (qs, ss) in kf.items():
                            th, Pm = state[k]; Pi = np.linalg.inv(Pm)
                            Pn = np.linalg.inv(Pi + Zl.T @ Zl / s2); thn = Pn @ (Pi @ th + Zl.T @ yl / s2)
                            state[k] = [thn, Pn + qs * Q]
                        hist_Z.append(Zl); hist_y.append(yl)
        print(tgt, 'done', flush=True)
    df = pd.DataFrame(rows); df.to_csv('ss_twin_rmse.csv', index=False)
    M = pd.DataFrame(mon); M.to_csv('ss_twin_monitor.csv', index=False)
    C = pd.DataFrame(cov); C.to_csv('ss_twin_cover.csv', index=False)
    t = df.groupby(['delta', 'nlab', 'method']).rmse.mean().unstack(['delta', 'nlab'])
    pd.set_option('display.width', 250); print(t.round(4).to_string())
    base = [m for m in t.index if not m.startswith('KF')]
    print('\nK1 check (KF vs best baseline per cell):')
    ok = True
    for c in t.columns:
        b = t.loc[base, c].idxmin(); r = t.loc['KF', c] / t.loc[b, c] - 1; ok &= r <= 0.01
        print('  shift=%.1f nlab=%d: KF %.4f, best baseline %s %.4f, rel %+.2f%%' % (c[0], c[1], t.loc['KF', c], b, t.loc[b, c], 100 * r))
    print('K1', 'PASS' if ok else 'FAIL')
    runs = M.groupby(['delta', 'nlab', 'target', 'seed']).alarm.any().groupby(['delta', 'nlab']).mean()
    print('\nRun-level alarm rate (any month):'); print(runs.round(3).to_string())
    fa = M[M.delta == 0].groupby(['nlab', 'target', 'seed']).alarm.any().groupby('nlab').mean()
    print('K2', 'PASS' if (fa <= 0.10).all() else 'FAIL', fa.round(3).to_dict())
    print('month-level alarm rate, no shift:', M[M.delta == 0].groupby('nlab').alarm.mean().round(4).to_dict())
    print('|z| quantiles no shift:', M[M.delta == 0].z.abs().quantile([.5, .9, .99]).round(2).to_dict(), '(N(0,1): 0.67, 1.64, 2.58)')
    post = M[(M.delta > 0) & (M.month >= SHIFT_M + 1)]
    print('detection after shift (any alarm in months 18-24):', post.groupby(['delta', 'nlab', 'target', 'seed']).alarm.any().groupby(['delta', 'nlab']).mean().round(3).to_dict())
    print('\n90% interval coverage (mean over target-months), no shift:', C[C.delta == 0].groupby('nlab').cover.mean().round(3).to_dict(),
          ' month 13 only:', C[(C.delta == 0) & (C.month == 13)].cover.mean().round(3))
    pc = C[C.delta == 0].groupby('target').cover.mean(); print('per-target coverage range: %.3f - %.3f' % (pc.min(), pc.max()))
