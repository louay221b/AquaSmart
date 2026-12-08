import numpy as np, math
from reference_ss_math import D,P,ALPHA,R,design as Zf
NLAB=[20,100]; SHIFTS=[0.,.3,1.]; SHIFT_M=17; ZCRIT=3.; Z90=1.6449
def ridge(Z, y, lam=0.0, prior=None):
    n = len(y); prior = np.zeros(P) if prior is None else prior
    return np.linalg.solve(Z.T @ Z / n + ALPHA * R + lam * np.eye(P), Z.T @ y / n + lam * prior)

def evaluate(target_rows, s, p):
    baselines=True
    tgt=p["target"]; ti=p["target_index"]
    data={(tgt,m):target_rows[target_rows[:,8]==m,:8] for m in range(12,24)}
    hp=dict(mu=np.array(s["mean"]),sd=np.array(s["sd"]),thT=np.array(s["model"]),s2=s["noise"],nu0=s["nu0"],Sig=np.diag(s["prior_diag"]),Q=np.diag(s["drift_diag"]))
    rows, mon, cov = [], [], []
    for seed in p["seeds"]:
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
    return dict(rmse=rows,monitor=mon,cover=cov)
