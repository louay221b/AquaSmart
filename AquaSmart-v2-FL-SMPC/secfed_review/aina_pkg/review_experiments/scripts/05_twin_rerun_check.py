"""Re-run the repository's V15C digital twin (ss_math.plain + ss_eval.evaluate) for all 15 targets and compare with its reference CSVs; print one example trajectory.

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

# ---- recorded cell 7 (run part) ----
import sys, pickle, numpy as np, pandas as pd, os
REPO = os.path.join(PKG, 'correction_v15c')
sys.path.insert(0, REPO)
import ss_math, ss_eval
good, data = pickle.load(open(CACHE, 'rb'))
def rows_of(site, months):
    return np.vstack([np.c_[data[(site, m)], np.full(len(data[(site, m)]), m)] for m in months])
recs = {'rmse': [], 'monitor': [], 'cover': []}; pubs = {}
for ti, tgt in enumerate(good):
    donors = {s: rows_of(s, range(12)) for s in good if s != tgt}
    s = ss_math.plain(donors); pubs[tgt] = s                      # population twin P published to this target
    p = dict(target=tgt, target_index=ti, seeds=[0, 1, 2, 3, 4])
    out = ss_eval.evaluate(rows_of(tgt, range(12, 24)), s, p)      # local twin: predict -> score -> update, 12 months
    for k in recs: recs[k] += out[k]
got = {k: pd.DataFrame(v) for k, v in recs.items()}
ref = {k: pd.read_csv(f'{REPO}/reference/ss2_{k}.csv') for k in ['rmse', 'monitor', 'cover']}

# ---- comparison with reference (recorded cell 8) ----
import pandas as pd, numpy as np, os
os.makedirs('dt_check', exist_ok=True)
summary = []
for k, val in [('rmse', ['rmse']), ('monitor', ['z']), ('cover', ['cover', 'width'])]:
    g, r = got[k], ref[k]
    keys = [c for c in ['target', 'seed', 'nlab', 'delta', 'month', 'method', 'variant'] if c in r.columns and c in g.columns]
    m = r.merge(g, on=keys, how='outer', suffixes=('_ref', '_rerun'), indicator=True)
    md = max(float((m[c + '_ref'] - m[c + '_rerun']).abs().max()) for c in val)
    extra = {}
    if k == 'monitor': extra['alarm_mismatches'] = int((m['alarm_ref'].astype(bool) != m['alarm_rerun'].astype(bool)).sum())
    summary.append(dict(output=k, rows_reference=len(r), rows_rerun=len(g), unmatched=int((m['_merge'] != 'both').sum()), max_abs_diff=md, **extra))
S = pd.DataFrame(summary); S.to_csv('dt_check/rerun_vs_reference.csv', index=False); print(S.to_string(index=False))
print('methods:', sorted(got['rmse'].method.unique()))
t0 = good[0]; P0 = pubs[t0]
print('target', t0, '| theta_T', np.round(P0['model'], 3), '\n diag Sigma', np.round(P0['prior_diag'], 4), '\n diag Q', np.round(P0['drift_diag'], 5), '\n s_bar', round(P0['noise'], 4), 'nu0', round(P0['nu0'], 2))
tr = got['rmse'].query("target==@t0 and seed==0 and nlab==20 and delta==1.0 and method in ['KF-site','KF-site, Q=0','Stale regional']").pivot(index='month', columns='method', values='rmse')
al = got['monitor'].query("target==@t0 and seed==0 and nlab==20 and delta==1.0 and variant=='KF-site'").set_index('month')[['z', 'alarm']]
tr = tr.join(al); tr.to_csv('dt_check/example_trajectory.csv'); print(tr.round(3).to_string())