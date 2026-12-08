"""Leave-one-site-out twin cold-start simulation (exploratory, plaintext, retrospective).
Regional twin = FedAvg trained on the K-1 other sites with the frozen V5/V6 config; the
held-out site and its test data never enter training, hyperparameter choice or the scaler.
Per held-out site j and local budget n: regional twin (no local data), local ridge (n obs),
site twin (regional twin adapted on n obs with the frozen SGD config)."""
import sys, json, argparse
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_scarcity as rs
a, f, r, bdg, v5 = rs.a, rs.f, rs.r, rs.bdg, rs.v5
bdg.validate_audit = lambda d, a: a['eligible_for_training']  # byte hashes differ; full-cap scores reproduced to 1e-16 (checked)
N_AQ = [5, 10, 15, 20, 30]; N_BD = [25, 50, 100, 300]

def models_for(w_reg, Xj, yj, rec, seed, idx):
    alpha, lam = rec['local_common']; pc = rec['sgd_config']
    out = {'regional_twin': w_reg}
    if len(yj) == 0: return out
    out['local_ridge'] = a.proximal(Xj, yj, w_reg, float(alpha), 0.0)
    out['site_twin'] = f.adapt(w_reg, {idx: ((Xj, yj), None)}, pc['alpha'], seed, pc['epochs'], pc['lr'])[idx]
    return out

def rmse(w, X, y): e = r.pred(w, X) - y; return float(np.sqrt(np.mean(e * e)))

def prep(data_dir, original):
    ponds, cl = f.load_ponds(data_dir); parts, counts, audit = v5.partition(ponds)
    strip = lambda d: {k: {x: y for x, y in v.items() if x != 'sha256'} for k, v in d.items()}
    if strip(cl) != strip(original['data']) or counts != original['counts'] or audit != original['audit']:
        raise ValueError('cohort/counts/calendar differ from V5')
    return {s: (pd.concat([x[0], x[1]], ignore_index=True), x[2]) for s, x in parts.items()}

def aqua(data_dir, plan, original):
    pairs = prep(data_dir, original); agg = {}
    for s, (tr, te) in sorted(pairs.items()):
        agg[s] = (tr.groupby('interval', sort=False).agg({**{c: 'mean' for c in a.FE}, a.TARGET: 'first'}).reset_index(),
                  te.groupby('interval', sort=False).agg({**{c: 'mean' for c in a.FE}, a.TARGET: 'first'}).reset_index())
    rows = []
    for rec in plan['frozen_models']:
        seed = rec['seed']
        for j in sorted(agg):
            others = [s for s in sorted(agg) if s != j]
            fb = pd.concat([agg[s][0].nitrate for s in others]).median()
            def arr(df, med): return (df[a.FE].assign(nitrate=df.nitrate.fillna(med)).to_numpy(float), np.log1p(df[a.TARGET].to_numpy(float)))
            Xo = {s: arr(agg[s][0], agg[s][0].nitrate.median() if agg[s][0].nitrate.notna().any() else fb) for s in others}
            x = np.vstack([Xo[s][0] for s in others]); mu = x.mean(0); sd = x.std(0) + 1e-9
            S = {s: (((Xo[s][0] - mu) / sd, Xo[s][1]),) * 2 for s in others}
            w = f.global_fit(S, rec['global_config'], seed, mode='plain')['w']
            medj = agg[j][0].nitrate.median() if agg[j][0].nitrate.notna().any() else fb
            Xt, yt = arr(agg[j][1], medj); Xt = (Xt - mu) / sd
            Xf, yf = arr(agg[j][0], medj); Xf = (Xf - mu) / sd
            for n in [0] + N_AQ:
                ix = rs.nested_indices(len(Xf), n, seed, j) if n else np.array([], int)
                m = models_for(w, Xf[ix], yf[ix], rec, seed, j)
                rows.append(dict(seed=seed, site=j, n=n, **{k: rmse(v, Xt, yt) for k, v in m.items()}, ntest=len(yt)))
        print('aqua seed', seed, 'done', flush=True)
    return rows

def bd(data_dir, plan, original):
    audit = original['audit']; names = audit['eligible_for_training']
    samples, moments, counts = bdg.collect(data_dir, audit, [0, 1, 2, 3, 4], 'test'); rows = []
    with bdg.dimension():
        for rec in plan['frozen_models']:
            seed = rec['seed']
            for j in names:
                others = [s for s in names if s != j]
                x = np.vstack([samples[(seed, s, 'train')][:, :bdg.D] for s in others]); mu = x.mean(0); sd = x.std(0); sd = np.where(sd < 1e-8, 1., sd)
                S = {s: (((samples[(seed, s, 'train')][:, :bdg.D] - mu) / sd, samples[(seed, s, 'train')][:, bdg.D]),) * 2 for s in others}
                w = f.global_fit(S, rec['global_config'], seed, mode='plain')['w']
                full = samples[(seed, j, 'train')]
                for n in [0] + N_BD:
                    ix = rs.nested_indices(len(full), n, seed, j) if n else np.array([], int)
                    Xj = (full[ix, :bdg.D] - mu) / sd; yj = full[ix, bdg.D]
                    m = models_for(w, Xj, yj, rec, seed, j)
                    rows.append(dict(seed=seed, site=j, n=n, **{k: bdg.moment_scores({j: v}, moments, mu, sd)['per_site'][j] for k, v in m.items()}))
            print('bdg2 seed', seed, 'done', flush=True)
    return rows

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset', required=True); ap.add_argument('--dataset-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True); ap.add_argument('--smoke', action='store_true'); A = ap.parse_args()
    src = rs.MANIFESTS[A.dataset]; original = rs.read_original(A.dataset, src); plan = rs.build_plan(A.dataset, src)
    if A.smoke: plan['frozen_models'] = plan['frozen_models'][:1]
    rows = (aqua if A.dataset == 'aquaculture' else bd)(A.dataset_dir, plan, original)
    A.out.write_text(json.dumps(rows)); print('saved', A.out, len(rows))
