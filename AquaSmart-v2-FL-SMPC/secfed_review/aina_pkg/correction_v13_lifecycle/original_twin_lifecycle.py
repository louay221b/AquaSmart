"""Chronological twin lifecycle on BDG2 (exploratory, plaintext, retrospective).
Initial twins: trained on 2016 (cap 250 rows per site-month, 3000 per site, as the frozen protocol).
Month m of 2017 is scored with exact second moments over ALL valid rows of the month.
Refresh policies use only rows older than start(m) minus 2 days (embargo), window = 3 months.
  stale        : initial regional twin and site twins, never refreshed
  local_m      : site twin re-adapted locally every month from the STALE regional twin (no traffic)
  fed_q / fed_m: regional twin re-trained by FedAvg every quarter / month (secure traffic), site twins re-adapted
  fed_q+local_m: quarterly regional refresh + monthly local re-adaptation
Scaler fixed at initial training. Traffic = rounds x measured secure bytes per round (K=15: 236.6 KB)."""
import sys, json, argparse
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_scarcity as rs
a, f, r, bdg = rs.a, rs.f, rs.r, rs.bdg
from audit_bdg2 import WEATHER, timestamps
D = bdg.D; PER = 250; SEEDS = [0, 1, 2, 3, 4]; WIN = 3; EMB = pd.Timedelta(days=2)
bdg.validate_audit = lambda d, a_: a_['eligible_for_training']
BYTES_ROUND = 236.6e3

def collect(directory, audit):
    names = audit['eligible_for_training']; md = pd.read_csv(directory / 'metadata.csv'); md['sqm'] = pd.to_numeric(md.sqm, errors='coerce')
    headers = pd.read_csv(directory / 'electricity.csv', nrows=0).columns
    md = md[md.site_id.astype(str).isin(names) & np.isfinite(md.sqm) & (md.sqm > 0) & md.building_id.isin(headers)]
    groups = {n: md[md.site_id.astype(str) == n] for n in names}
    wx = pd.read_csv(directory / 'weather.csv', usecols=['timestamp', 'site_id'] + WEATHER); wx.timestamp = timestamps(wx.timestamp)
    for c in WEATHER: wx[c] = pd.to_numeric(wx[c], errors='coerce')
    wx = wx.set_index(['site_id', 'timestamp'])[WEATHER]
    rng = {s: np.random.default_rng(777 + s) for s in SEEDS}
    buf = {}; mom = {}
    for chunk in pd.read_csv(directory / 'electricity.csv', usecols=['timestamp'] + list(md.building_id), chunksize=168):
        t = timestamps(chunk.timestamp); hour = t.dt.hour.to_numpy(); sine = np.sin(2 * np.pi * hour / 24); cosine = np.cos(2 * np.pi * hour / 24); wkd = (t.dt.dayofweek.to_numpy() >= 5).astype(float)
        mon = (t.dt.year.to_numpy() - 2016) * 12 + t.dt.month.to_numpy() - 1; secs = (t.astype('int64') // 10**9).to_numpy()
        for n, g in groups.items():
            vals = chunk[list(g.building_id)].apply(pd.to_numeric, errors='coerce').to_numpy(float)
            w = wx.reindex(pd.MultiIndex.from_arrays([[n] * len(t), t], names=['site_id', 'timestamp'])).to_numpy(float)
            valid = np.isfinite(vals) & (vals > 0) & np.isfinite(w).all(axis=1)[:, None]; areas = np.log(g.sqm.to_numpy(float))
            ii, jj = np.nonzero(valid)
            if not len(ii): continue
            rows = np.column_stack((w[ii], sine[ii], cosine[ii], wkd[ii], areas[jj], np.log1p(vals[ii, jj]), secs[ii])); mm = mon[ii]
            for m in np.unique(mm):
                sel = rows[mm == m]
                if m >= 12:
                    z = np.column_stack((sel[:, :D], np.ones(len(sel)), sel[:, D])); mom[(n, int(m))] = mom.get((n, int(m)), 0) + z.T @ z
                for s in SEEDS:
                    key = rng[s].random(len(sel)); old = buf.get((s, n, int(m)))
                    cand = sel if old is None else np.vstack([old[0], sel]); ck = key if old is None else np.r_[old[1], key]
                    o = np.argsort(ck)[:PER]; buf[(s, n, int(m))] = (cand[o], ck[o])
    return {k: v[0] for k, v in buf.items()}, mom, names

def scores(models, mom, m, mu, sd):
    per = {}
    for n, w in models.items():
        M = mom[(n, m)]; N = M[D, D]; slopes = w[:-1] / sd; v = np.r_[slopes, w[-1] - mu @ slopes, -1.]
        per[n] = float(np.sqrt(max(0., v @ M @ v) / N))
    return per

def run(directory, out, cache):
    src = rs.MANIFESTS['bdg2']; original = rs.read_original('bdg2', src); plan = rs.build_plan('bdg2', src)
    if cache.exists():
        import pickle; buf, mom, names = pickle.load(open(cache, 'rb'))
    else:
        buf, mom, names = collect(directory, original['audit']); import pickle; pickle.dump((buf, mom, names), open(cache, 'wb'))
    print('collected', len(buf), flush=True); rows = []
    with bdg.dimension():
        for rec in plan['frozen_models']:
            seed = rec['seed']; gc = rec['global_config']; pc = rec['sgd_config']
            S0raw = {n: np.vstack([buf[(seed, n, m)] for m in range(12)]) for n in names}
            x = np.vstack([v[:, :D] for v in S0raw.values()]); mu = x.mean(0); sd = x.std(0); sd = np.where(sd < 1e-8, 1., sd)
            def S_of(win_rows): return {n: (((v[:, :D] - mu) / sd, v[:, D]),) * 2 for n, v in win_rows.items()}
            def fit(win_rows):
                S = S_of(win_rows); w = f.global_fit(S, gc, seed, mode='plain')['w']; return w, f.adapt(w, S, pc['alpha'], seed, pc['epochs'], pc['lr'])
            w0, site0 = fit(S0raw)
            def window(m):
                cut = (pd.Timestamp('2016-01-01') + pd.DateOffset(months=m) - EMB).timestamp(); out_ = {}
                for n in names:
                    v = np.vstack([buf[(seed, n, k)] for k in range(max(0, m - WIN), m) if (seed, n, k) in buf]); out_[n] = v[v[:, D + 1] < cut]
                return out_
            def adapt_only(wreg, win): S = S_of(win); return f.adapt(wreg, S, pc['alpha'], seed, pc['epochs'], pc['lr'])
            state = {p: (w0, site0) for p in ['stale', 'local_m', 'fed_q', 'fed_m', 'fed_q+local_m']}; traffic = {p: 0.0 for p in state}
            for m in range(12, 24):
                win = window(m)
                if (m - 12) % 3 == 0:
                    wq, sq = fit(win); state['fed_q'] = (wq, sq); traffic['fed_q'] += gc['rounds'] * BYTES_ROUND
                    state['fed_q+local_m'] = (wq, sq); traffic['fed_q+local_m'] += gc['rounds'] * BYTES_ROUND
                wm, sm = fit(win); state['fed_m'] = (wm, sm); traffic['fed_m'] += gc['rounds'] * BYTES_ROUND
                state['local_m'] = (w0, adapt_only(w0, win))
                if (m - 12) % 3 != 0: state['fed_q+local_m'] = (state['fed_q+local_m'][0], adapt_only(state['fed_q+local_m'][0], win))
                for p, (wr, st) in state.items():
                    sc_site = scores(st, mom, m, mu, sd); sc_reg = scores({n: wr for n in names}, mom, m, mu, sd)
                    for n in names: rows.append(dict(seed=seed, month=m - 12 + 1, policy=p, site=n, site_twin=sc_site[n], regional=sc_reg[n], cum_MB=traffic[p] / 1e6))
            print('seed', seed, 'done', flush=True)
    Path(out).write_text(json.dumps(rows)); print('saved', out, len(rows))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--dataset-dir', type=Path, required=True); ap.add_argument('--out', required=True); ap.add_argument('--win', type=int, default=3); ap.add_argument('--cache', type=Path, default=Path('/tmp/lifecycle_cache.pkl')); A = ap.parse_args()
    WIN = A.win; run(A.dataset_dir, A.out, A.cache)
